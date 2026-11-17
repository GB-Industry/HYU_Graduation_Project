"""CPU-only guardian tests. All GPU/NVML queries and native tracing are fakes."""
import copy
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from scripts import research_monitor as monitor


class ResearchMonitorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(self.tmp.cleanup)
        self.output = Path(self.tmp.name)
        self.job = dict(id="cpu-only-research-job", output=str(self.output), pid=900001,
                        process_start=100., owner_pid=os.getpid(), owner_start=monitor.process_start(os.getpid()),
                        guardian_pid=os.getpid(), guardian_start=monitor.process_start(os.getpid()),
                        started_clock=100., runtime_cap_s=1000, config={},
                        boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip())
        self.rules = dict(schema="research_local_v1", authorization_id="macro2-research-mode-v1",
                          max_workers=1, aggregate_runtime_s=172800)
        self.owned = self.output / "owned.json"
        self.auth = self.output / "authorization.json"
        self.device = dict(used_bytes=monitor.GIB, total_bytes=8 * monitor.GIB,
                           free_bytes=7 * monitor.GIB, temperature_c=40, ecc_uncorrected=[None, 0])
        self.now = 100.
        self.gpu_calls = 0

    def record(self, pid=900001, **overrides):
        return dict(dict(pid=pid, process_start=100., ppid=0, pgid=900001, sid=900001,
                         rss_bytes=1024, cpu_s=2., threads=3, exe="/usr/bin/sleep",
                         cmdline=["sleep", "60"], cwd=str(monitor.ROOT), token=None, role="member"), **overrides)

    def tree(self, job):
        job["_known"] = {str(job["pid"]): job["process_start"]}
        return dict(id=job["id"], pid=job["pid"], process_start=job["process_start"], boot_id=job["boot_id"],
                    at_clock=self.now, rss_bytes=1024, cpu_s=2., complete=True, processes=[self.record()])

    def run_watch(self, *, gpu=None, memory=None, tree=None, ticks=3, cleanup=True, factory=None, sleeper=None, owner_alive=True):
        monitor.atomic_json(self.owned, self.job)
        monitor.atomic_json(self.auth, self.rules)

        def query(job):
            self.gpu_calls += 1
            return gpu(job) if gpu else dict(devices=[copy.deepcopy(self.device)])

        def sleep(seconds):
            self.assertEqual(seconds, .5)
            self.now += seconds
            if sleeper:
                sleeper(seconds)
            if self.now >= 100 + ticks * .5:
                (self.output / "stop-monitor").touch()

        with patch.object(monitor, "clock", side_effect=lambda: self.now), \
             patch.object(monitor, "alive", side_effect=lambda pid, start: owner_alive or pid != self.job["owner_pid"]), \
             patch.object(monitor, "snapshot", side_effect=tree or self.tree), \
             patch.object(monitor, "cleanup", return_value=cleanup) as cleaned, \
             patch.object(monitor, "query_gpu", side_effect=AssertionError("Real GPU query forbidden")):
            result = monitor.watch(self.owned, self.auth, gpu_query=query,
                                   memory_query=memory or (lambda: dict(available_bytes=16 * monitor.GIB)),
                                   sleep=sleep, nvml_factory=factory)
        return result, cleaned

    def test_atomic_regular_json_and_unlinked_old_reader(self):
        path = self.output / "lease.json"
        monitor.atomic_json(path, {"generation": 1})
        original = os.open

        def opened_then_replaced(name, flags, *args, **kwargs):
            fd = original(name, flags, *args, **kwargs)
            if Path(name) == path:
                monitor.atomic_json(path, {"generation": 2})
                self.assertEqual(os.fstat(fd).st_nlink, 0)
            return fd

        with patch.object(monitor.os, "open", side_effect=opened_then_replaced):
            self.assertEqual(monitor.read_json(path), {"generation": 1})
        self.assertEqual(monitor.read_json(path), {"generation": 2})
        link = self.output / "symlink"
        link.symlink_to(path)
        with self.assertRaises((OSError, ValueError)):
            monitor.read_json(link)
        with self.assertRaises(ValueError):
            monitor.atomic_json(link, {})
        os.link(path, self.output / "hardlink")
        with self.assertRaises(ValueError):
            monitor.read_json(path)
        with self.assertRaises(ValueError):
            monitor.atomic_json(self.output, {})
        fifo = self.output / "fifo"
        os.mkfifo(fifo)
        with self.assertRaises(ValueError):
            monitor.read_json(fifo)

    def test_proc_ticks_clock_and_pid_lifetime(self):
        fields = monitor._fields(os.getpid())
        self.assertEqual(monitor.process_start(os.getpid()), int(fields[19]) / monitor.HZ)
        self.assertTrue(monitor.alive(os.getpid(), monitor.process_start(os.getpid())))
        self.assertFalse(monitor.alive(os.getpid(), monitor.process_start(os.getpid()) + 1))
        self.assertFalse(monitor.alive(999999999, 1))
        record = monitor._record(os.getpid())
        self.assertEqual(record["pid"], os.getpid())
        self.assertEqual(record["pgid"], os.getpgrp())
        self.assertGreater(record["rss_bytes"], 0)
        self.assertGreaterEqual(record["threads"], 1)
        with patch.object(monitor.time, "clock_gettime", return_value=123.) as gettime:
            self.assertEqual(monitor.clock(), 123.)
            gettime.assert_called_once_with(time.CLOCK_BOOTTIME)
        query = Mock(pid=os.getpid(), returncode=0)
        query.communicate.return_value = ("1024, 8192, 7168, 40, N/A, 0\n", None)
        query.poll.return_value = 0
        with patch.object(monitor.subprocess, "Popen", return_value=query) as popen, \
             patch.object(monitor, "snapshot", side_effect=self.tree):
            gpu = monitor.query_gpu(self.job)
            self.assertEqual(gpu["devices"][0], self.device)
            self.assertLessEqual(query.communicate.call_args_list[0].kwargs["timeout"], 2)
            self.assertIn("tree", gpu)
            self.assertIn("memory.free", popen.call_args.args[0][1])
            query.communicate.side_effect = [subprocess.TimeoutExpired("FAKE", 2), ("", None)]
            query.poll.return_value = None
            with self.assertRaises(subprocess.TimeoutExpired):
                monitor.query_gpu(self.job)
            query.kill.assert_called_once()

    def test_snapshot_unlimited_members_auxiliary_ram_and_reparent_proof(self):
        records = {p: self.record(p, ppid=900001, pgid=p, sid=p) for p in range(900002, 900102)}
        records[900001] = self.record()
        records[900200] = self.record(900200, ppid=1, token=self.job["id"], sid=900200, pgid=900200)
        records[900201] = self.record(900201, ppid=1, sid=900201, pgid=900201)
        records[10] = self.record(10, sid=10, pgid=10)
        records[11] = self.record(11, sid=11, pgid=11)
        records[12] = self.record(12, ppid=11, sid=12, pgid=12)
        job = dict(self.job, owner_pid=10, owner_start=100., guardian_pid=11, guardian_start=100., _aux={"12": 100.})
        with patch.object(monitor.Path, "iterdir", return_value=[Path(str(p)) for p in records]), \
             patch.object(monitor, "_record", side_effect=records.get), patch.object(monitor, "alive", return_value=True):
            tree = monitor.snapshot(job)
            self.assertEqual(len(tree["processes"]), 105)
            self.assertEqual(tree["rss_bytes"], 105 * 1024)
            self.assertEqual(tree["cpu_s"], 210.)
            records[900002].update(ppid=1, token=None)
            records[900003].update(ppid=1, process_start=101.)  # PID reused, no ownership proof.
            records[900200].update(token=None)
            again = monitor.snapshot(job)
            pids = {r["pid"] for r in again["processes"]}
            self.assertIn(900002, pids)
            self.assertIn(900200, pids)
            self.assertNotIn(900003, pids)
            self.assertNotIn(900201, pids)
            records.pop(900002)
            incomplete = monitor.snapshot(job)
            self.assertFalse(incomplete["complete"])
            self.assertIn("900002", job["_known"])

    def test_provenance_not_argv_allowlist_and_review_escalation(self):
        for command in (["gcc", "--brand-new-flag"], ["python3", "-m", "jax.anything"],
                        ["python3", "-c", "any code"], ["ffmpeg", "novel-render-arguments"]):
            exe = "/usr/bin/python3" if command[0] == "python3" else "/usr/bin/" + command[0]
            self.assertEqual(monitor.provenance(self.record(exe=exe, cmdline=command), self.job), "trusted")
        temp = self.output / "compiler-tmp"
        temp.mkdir()
        self.assertEqual(monitor.provenance(self.record(exe=str(temp / "new-compiler-helper")), self.job), "trusted")
        venv = self.output / "user-venv"
        venv.mkdir()
        (venv / "pyvenv.cfg").write_text("home = /usr/bin\n")
        tool = venv / "custom-tool"
        tool.touch()
        self.assertEqual(monitor.provenance(self.record(exe=str(tool)), self.job), "trusted")
        external = self.record(exe="/usr/bin/python3", cmdline=["python3", "-X", "dev", str(self.output / "train.py")])
        self.assertEqual(monitor.provenance(external, self.job), "recoverable_untrusted")
        job = dict(self.job, provenance_review=[dict(pid=external["pid"], process_start=100.,
                   finding="external_project", evidence="Causal review identified an independent project")])
        self.assertEqual(monitor.provenance(external, job), "unauthorized_compute")
        external["process_start"] = 101.
        self.assertEqual(monitor.provenance(external, job), "recoverable_untrusted")
        escape = temp / "escape"
        escape.symlink_to(self.output / "outside")
        self.assertEqual(monitor.provenance(self.record(exe=str(escape)), self.job), "recoverable_untrusted")

    def test_cleanup_real_group_detached_token_lost_helpers_and_unrelated(self):
        def reap(process):
            if process.poll() is None:
                process.kill()
            process.wait(timeout=2)

        worker = subprocess.Popen([sys.executable, "-c",
            "import os,subprocess,time; "
            "a=subprocess.Popen(['/usr/bin/sleep','60'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL); "
            "b=subprocess.Popen(['/usr/bin/sleep','60'],start_new_session=True,env={},stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL); "
            "print(a.pid,b.pid,flush=True); time.sleep(60)"], stdout=subprocess.PIPE, text=True,
            stderr=subprocess.DEVNULL, start_new_session=True, env={**os.environ, monitor.TOKEN: self.job["id"]})
        self.addCleanup(worker.stdout.close)
        children = [int(p) for p in worker.stdout.readline().split()]
        identities = {p: monitor.process_start(p) for p in children}
        unrelated = subprocess.Popen(["/usr/bin/sleep", "60"], start_new_session=True)
        self.addCleanup(reap, unrelated)
        monitor._signal(unrelated.pid, monitor.process_start(unrelated.pid) + 1, signal.SIGKILL)
        self.assertIsNone(unrelated.poll())
        job = dict(self.job, pid=worker.pid, process_start=monitor.process_start(worker.pid))
        self.addCleanup(reap, worker)
        self.addCleanup(lambda: monitor.cleanup(job, timeout_s=2))
        tree = monitor.snapshot(job)
        self.assertTrue(set(children).issubset({r["pid"] for r in tree["processes"]}))
        monitor.atomic_json(self.output / "resource.json", tree)
        worker.terminate()
        worker.wait(timeout=2)
        # A fresh parent-side job reload must recover detached, env-cleared identities.
        job.pop("_known")
        self.assertTrue(monitor.cleanup(job, timeout_s=2))
        self.assertTrue(all(not monitor.alive(p, start) for p, start in identities.items()))
        self.assertIsNone(unrelated.poll())

    def test_watch_ready_complete_lease_novel_commands_spikes_and_optional_nvml(self):
        self.rules["gpu_monitor"] = {"gpu_uuid": "CPU-ONLY-PIN"}
        nvml = Mock()
        nvml.sample.side_effect = [dict(status="complete", processes={"900001": dict(context_classes=["compute", "graphics"], bytes=123)}),
                                   RuntimeError("optional driver failure"), dict(status="unavailable")]
        factory = Mock(return_value=nvml)

        def tree(job):
            result = self.tree(job)
            count = 1 if self.gpu_calls == 0 else 100
            job["_known"] = {str(p): 100. for p in range(count)}
            return result

        result, cleaned = self.run_watch(tree=tree, factory=factory)
        self.assertIsNone(result)
        cleaned.assert_not_called()
        lease = monitor.read_json(self.output / "resource.json")
        self.assertTrue(lease["guardian_ready"])
        self.assertEqual(lease["guardian_pid"], os.getpid())
        self.assertEqual(lease["gpu"]["per_pid"]["status"], "unavailable")
        self.assertEqual(nvml.sample.call_args.kwargs["identities"], {900001: "100.0"})
        factory.assert_called_once_with(self.rules["gpu_monitor"])
        nvml.close.assert_called_once()
        log = (self.output / "monitor.jsonl").read_text()
        self.assertIn("New trusted command", log)
        self.assertIn("Child spike", log)
        self.assertIn("Optional per-PID GPU telemetry failed", log)
        self.assertFalse((self.output / "hard_event.json").exists())

    def test_watch_unsafe_resources_immediately_hard_without_lease(self):
        changes = [("used_bytes", 6 * monitor.GIB), ("free_bytes", monitor.GIB - 1),
                   ("temperature_c", 83), ("ecc_uncorrected", [0, 1]), ("rss", 9 * monitor.GIB),
                   ("host", 7 * monitor.GIB)]
        for key, value in changes:
            with self.subTest(resource=key):
                device = dict(self.device, **({key: value} if key not in ("rss", "host") else {}))
                def tree(job):
                    return dict(self.tree(job), rss_bytes=value if key == "rss" else 1024)
                event, cleaned = self.run_watch(gpu=lambda job: dict(devices=[device]), tree=tree,
                    memory=lambda: dict(available_bytes=value if key == "host" else 16 * monitor.GIB))
                self.assertEqual(event["class"], "unsafe_resources")
                cleaned.assert_called_once()
                self.assertFalse((self.output / "resource.json").exists())
                self.assertEqual(monitor.read_json(self.output / "hard_event.json")["class"], "unsafe_resources")

    def test_sampling_transients_recover_but_no_fresh_lease_on_failure(self):
        def gpu(job):
            if self.gpu_calls in (1, 2):
                raise subprocess.TimeoutExpired("FAKE GPU", 2)
            if self.gpu_calls >= 5:
                return dict(devices=[dict(self.device, temperature_c=float("nan"))])
            return dict(devices=[self.device])
        event, cleaned = self.run_watch(gpu=gpu, ticks=40)
        self.assertEqual(event["class"], "supervision_lost")
        self.assertGreaterEqual(self.now, 114.)
        self.assertLess(self.now, 120.)
        self.assertEqual(monitor.read_json(self.output / "resource.json")["at_clock"], 101.5)
        cleaned.assert_called_once()
        self.assertEqual(monitor.read_json(self.output / "hard_event.json")["class"], "supervision_lost")
        for name in ("resource.json", "stop-monitor", "hard_event.json"):
            (self.output / name).unlink(missing_ok=True)
        self.now = 100.
        event, _ = self.run_watch(tree=lambda job: dict(self.tree(job), complete=False), ticks=40)
        self.assertEqual(event["class"], "supervision_lost")
        self.assertFalse((self.output / "resource.json").exists())

    def test_recoverable_deadline_launcher_provenance_and_authority_failure(self):
        for case in ("deadline", "owner", "untrusted", "confirmed", "cleanup", "authority", "authority_refresh"):
            with self.subTest(case=case):
                for name in ("job_event.json", "hard_event.json", "stop-monitor", "resource.json"):
                    (self.output / name).unlink(missing_ok=True)
                self.now = 100.
                self.job["runtime_cap_s"] = 15 if case in ("deadline", "cleanup") else 1000
                self.rules["max_workers"] = 2 if case == "authority" else 1
                if case == "confirmed":
                    self.job["provenance_review"] = [dict(pid=900001, process_start=100.,
                        finding="independent_training", evidence="Reviewed independent training entry point")]
                else:
                    self.job.pop("provenance_review", None)
                def tree(job):
                    return self.tree(job) if case == "authority_refresh" else dict(
                        self.tree(job), processes=[self.record(exe=str(self.output / "unknown"))])
                def sleeper(seconds):
                    if case == "authority_refresh":
                        monitor.atomic_json(self.auth, dict(self.rules, max_workers=2))
                if case == "owner":
                    self.job["owner_pid"] = 900099
                event, _ = self.run_watch(tree=tree, cleanup=case != "cleanup", owner_alive=case != "owner", sleeper=sleeper)
                self.job["owner_pid"] = os.getpid()
                expected = {"deadline": "recoverable_deadline", "owner": "recoverable_launcher_lost", "untrusted": "recoverable_untrusted",
                             "confirmed": "unauthorized_compute", "cleanup": "supervision_lost", "authority": "supervision_lost",
                             "authority_refresh": "supervision_lost"}[case]
                self.assertEqual(event["class"], expected)
                self.assertEqual((self.output / "hard_event.json").exists(), case in ("confirmed", "cleanup", "authority", "authority_refresh"))

    def test_native_trace_consent_overflow_and_log_rotation_are_warnings(self):
        monitor.atomic_json(self.output / "trace-permission.json", {k: self.job[k] for k in ("pid", "process_start", "guardian_pid")})
        (self.output / "native-process.900001").touch()
        tracer = Mock()
        tracer.pid = 900010
        tracer.poll.return_value = None
        with patch.object(monitor.subprocess, "Popen", return_value=tracer) as popen, \
             patch.object(monitor, "process_start", return_value=self.job["guardian_start"]), \
             patch.object(monitor, "TRACE_BYTES", -1), patch.object(monitor, "LOG_BYTES", 1024):
            result, cleaned = self.run_watch(ticks=24)
        self.assertIsNone(result)
        cleaned.assert_not_called()
        popen.assert_called_once()
        self.assertIn("trace=process", popen.call_args.args[0])
        tracer.terminate.assert_called_once()
        tracer.wait.assert_called_once()
        self.assertTrue(monitor.read_json(self.output / "resource.json")["guardian_ready"])
        self.assertFalse((self.output / "hard_event.json").exists())
        self.assertLessEqual((self.output / "monitor.jsonl").stat().st_size, 1024)
        self.assertTrue((self.output / "monitor.jsonl.1").exists())


if __name__ == "__main__":
    unittest.main()
