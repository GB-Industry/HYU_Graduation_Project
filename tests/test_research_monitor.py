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

    def test_runtime_publication_does_not_wait_for_durable_storage(self):
        path = self.output / "ephemeral-lease.json"
        with patch.object(monitor.os, "fsync") as sync:
            monitor.atomic_json(path, {"sequence": 1})
            sync.assert_not_called()
            self.assertEqual(monitor.read_json(path), {"sequence": 1})
            monitor.atomic_json(path, {"sequence": 2}, durable=True)
            sync.assert_called_once()
        self.assertEqual(monitor.read_json(path), {"sequence": 2})

    def tree(self, job):
        job["_known"] = {str(job["pid"]): job["process_start"]}
        return dict(id=job["id"], pid=job["pid"], process_start=job["process_start"], boot_id=job["boot_id"],
                    at_clock=self.now, rss_bytes=1024, cpu_s=2., ownership_complete=True, complete=True,
                    processes=[self.record()])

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

    def test_record_metadata_gaps_are_independent_and_zombies_are_not_live(self):
        for missing in ("exe", "cmdline", "cwd"):
            with self.subTest(missing=missing):
                fields = monitor._fields(os.getpid())
                fields[0], fields[19] = "R", str(100 * monitor.HZ)

                def readlink(path):
                    if path.endswith("/" + missing):
                        raise FileNotFoundError(path)
                    return "/usr/bin/sleep" if path.endswith("/exe") else str(monitor.ROOT)

                reads = [FileNotFoundError("cmdline") if missing == "cmdline" else b"sleep\0", b""]
                with patch.object(monitor, "_fields", return_value=fields), \
                     patch.object(monitor.os, "readlink", side_effect=readlink), \
                     patch.object(monitor.Path, "read_bytes", side_effect=reads), \
                     patch.object(monitor, "_regular") as regular:
                    record = monitor._record(900010)
                    self.assertEqual(record["process_start"], 100.)
                    self.assertTrue(monitor.alive(900010, 100.))
                    expected = dict(exe="/usr/bin/sleep", cmdline=["sleep"], cwd=str(monitor.ROOT))
                    expected[missing] = None
                    self.assertEqual({k: record[k] for k in expected}, expected)
                    for state in ("Z", "X"):
                        fields[0] = state
                        self.assertIsNone(monitor._record(900010))
                        self.assertFalse(monitor.alive(900010, 100.))
                    regular.assert_not_called()  # proc fields do not use JSON inode checks.

    def test_cleanup_empty_targets_ignores_protected_metadata_and_exit_race(self):
        for role, exits in (("owner", False), ("guardian", False), ("guardian", True)):
            with self.subTest(role=role, exits_after_collection=exits):
                job = dict(self.job, owner_pid=10, owner_start=100., guardian_pid=11, guardian_start=100.)
                records = {p: self.record(p, pgid=p, sid=p) for p in (10, 11)}
                pid = 10 if role == "owner" else 11

                def collect(p):
                    record = records.get(p)
                    if p == pid and exits and record and record["cwd"] is None:
                        records.pop(p, None)  # Exit after _record's final live check.
                    return record

                with patch.object(monitor.Path, "iterdir", side_effect=lambda: [Path(str(p)) for p in records]), \
                     patch.object(monitor, "_record", side_effect=collect), \
                     patch.object(monitor, "alive", side_effect=lambda p, start: p in records and start == 100.), \
                     patch.object(monitor, "snapshot", wraps=monitor.snapshot) as sampled, \
                     patch.object(monitor, "_signal") as sent, patch.object(monitor.os, "killpg") as group, \
                     patch.object(monitor.time, "sleep") as slept:
                    if exits:
                        monitor.atomic_json(self.owned, job)
                        forbidden = Mock(side_effect=AssertionError("Worker already exited; queries forbidden"))
                        self.assertIsNone(monitor.watch(self.owned, self.auth, gpu_query=forbidden, memory_query=forbidden))
                        forbidden.assert_not_called()
                        self.assertFalse((self.output / "hard_event.json").exists())
                        sampled.reset_mock()
                    records[pid].update(exe=None, cmdline=None, cwd=None)
                    self.assertTrue(monitor.cleanup(job, timeout_s=10))
                    self.assertEqual(sampled.call_count, 1)
                    self.assertEqual(job["_known"], {})
                    self.assertEqual(job["_aux"], {})
                    observation = monitor.read_json(self.output / f"cleanup-observation-{os.getpid()}.json")
                    self.assertTrue(observation["verified"])
                    self.assertTrue(observation["census"]["ownership_complete"])
                    self.assertTrue(observation["census"]["complete"])
                    slept.assert_not_called()
                    sent.assert_not_called()
                    group.assert_not_called()
                    if not exits:
                        records[pid]["cwd"] = str(monitor.ROOT)
                    self.assertTrue(monitor.cleanup(job, timeout_s=10))

    def test_cleanup_tracer_exit_during_parent_snapshot_recovers(self):
        job = dict(self.job, owner_pid=10, owner_start=100., guardian_pid=11, guardian_start=100.)
        tracer = self.record(12, ppid=11, pgid=12, sid=12, exe=None, cmdline=None, cwd=None, role="aux")
        monitor.atomic_json(self.output / "resource.json", dict(self.tree(job), processes=[self.record(), tracer]))
        records = {p: self.record(p, pgid=p, sid=p) for p in (10, 11)}
        records[12] = tracer

        def collect(pid):
            record = records.get(pid)
            if pid == 12:
                records.pop(pid, None)  # The tracer exits after being sampled.
            return record

        with patch.object(monitor.Path, "iterdir", side_effect=lambda: [Path(str(p)) for p in records]), \
             patch.object(monitor, "_record", side_effect=collect), \
             patch.object(monitor, "alive", side_effect=lambda pid, start: pid in records and start == 100.), \
             patch.object(monitor, "_signal") as sent, patch.object(monitor.os, "killpg") as group, \
             patch.object(monitor.time, "sleep") as slept:
            self.assertTrue(monitor.cleanup(job))
            sent.assert_called_once_with(12, 100., signal.SIGTERM)
            group.assert_not_called()
            slept.assert_called_once()
            self.assertEqual(job["_known"], {})
            self.assertEqual(job["_aux"], {})

    def test_cleanup_missing_live_owned_identity_is_not_an_empty_tree_proof(self):
        def sleep(seconds):
            self.now += seconds

        for role in ("member", "aux"):
            for state in ("live_unreadable", "zombie", "exited", "pid_reused"):
                with self.subTest(role=role, state=state):
                    self.now = 100.
                    job = dict(self.job, owner_pid=10, owner_start=100., guardian_pid=11, guardian_start=100.)
                    saved = self.record(12, ppid=1, sid=12, pgid=12, role=role)
                    monitor.atomic_json(self.output / "resource.json", dict(self.tree(job), processes=[saved]))
                    records = {p: self.record(p, pgid=p, sid=p) for p in (10, 11)}
                    if state == "pid_reused":
                        records[12] = dict(saved, process_start=101.)

                    def alive(pid, start):
                        return (pid in records and start == records[pid]["process_start"]) or (
                            pid == 12 and start == 100. and state == "live_unreadable")

                    with patch.object(monitor.Path, "iterdir", return_value=[Path(str(p)) for p in records]), \
                         patch.object(monitor, "_record", side_effect=records.get), \
                         patch.object(monitor, "alive", side_effect=alive), \
                         patch.object(monitor, "clock", side_effect=lambda: self.now), \
                         patch.object(monitor.time, "sleep", side_effect=sleep) as slept, \
                         patch.object(monitor, "_signal") as sent, patch.object(monitor.os, "killpg") as group:
                        self.assertEqual(monitor.cleanup(job, timeout_s=.2), state != "live_unreadable")
                        known = job["_known" if role == "member" else "_aux"]
                        self.assertEqual(known, {"12": 100.} if state == "live_unreadable" else {})
                        observation = monitor.read_json(self.output / f"cleanup-observation-{os.getpid()}.json")
                        self.assertEqual(observation["verified"], state != "live_unreadable")
                        self.assertEqual(observation["census"]["ownership_complete"], state != "live_unreadable")
                        if state == "live_unreadable":
                            self.assertGreater(slept.call_count, 0)
                            self.assertAlmostEqual(self.now, 100.2)
                            self.assertIn("unresolved", observation["reason"])
                        else:
                            slept.assert_not_called()
                        sent.assert_not_called()
                        group.assert_not_called()

    def test_cleanup_retries_missing_identities_until_known_group_and_aux_are_gone(self):
        job = dict(self.job, owner_pid=10, owner_start=100., guardian_pid=11, guardian_start=100.)
        member = self.record(900002, ppid=1)
        auxiliary = self.record(12, ppid=1, pgid=12, sid=12, role="aux")
        monitor.atomic_json(self.output / "resource.json",
                            dict(self.tree(job), processes=[self.record(), member, auxiliary]))
        records = {p: self.record(p, pgid=p, sid=p) for p in (10, 11)}
        live = {p: 100. for p in (10, 11, 12, 900002)}
        rounds = 0

        def sleep(seconds):
            nonlocal rounds
            self.now += seconds
            rounds += 1
            if rounds == 1:
                records.update({900002: member, 12: auxiliary, 900003: self.record(900003, ppid=1)})
                live[900003] = 100.

        def stop(pid, start, sig):
            self.assertEqual(start, 100.)
            records.pop(pid, None)
            live.pop(pid, None)

        with patch.object(monitor.Path, "iterdir", side_effect=lambda: [Path(str(p)) for p in records]), \
             patch.object(monitor, "_record", side_effect=records.get), \
             patch.object(monitor, "alive", side_effect=lambda pid, start: live.get(pid) == start), \
             patch.object(monitor, "clock", side_effect=lambda: self.now), \
             patch.object(monitor.time, "sleep", side_effect=sleep), \
             patch.object(monitor, "_signal", side_effect=stop) as sent, \
             patch.object(monitor.os, "killpg") as group:
            self.assertTrue(monitor.cleanup(job, timeout_s=1))
        self.assertGreaterEqual(rounds, 2)
        self.assertEqual({call.args[0] for call in sent.call_args_list}, {12, 900002, 900003})
        self.assertEqual(group.call_count, 1)
        self.assertEqual(group.call_args.args[0], job["pid"])
        self.assertEqual(job["_known"], {})
        self.assertEqual(job["_aux"], {})
        observation = monitor.read_json(self.output / f"cleanup-observation-{os.getpid()}.json")
        self.assertTrue(observation["verified"])
        self.assertTrue(observation["census"]["ownership_complete"])
        self.assertEqual({r["role"] for r in observation["census"]["processes"]}, {"owner", "guardian"})

    def test_snapshot_live_member_metadata_gap_keeps_ownership_not_sample_completeness(self):
        records = {900001: self.record(exe=None, cmdline=None, cwd=None)}
        job = dict(self.job, owner_pid=10, owner_start=100., guardian_pid=11, guardian_start=100.)
        with patch.object(monitor.Path, "iterdir", return_value=[Path("900001")]), \
             patch.object(monitor, "_record", side_effect=records.get), \
             patch.object(monitor, "alive", side_effect=lambda pid, start: pid == 900001 and start == 100.):
            tree = monitor.snapshot(job)
        self.assertTrue(tree["ownership_complete"])
        self.assertFalse(tree["complete"])
        self.assertEqual(tree["rss_bytes"], 1024)
        self.assertEqual(job["_known"], {"900001": 100.})

    def test_numeric_census_preserves_detached_token_lost_and_unreadable_owned(self):
        records = {900001: self.record(), 900002: self.record(900002, ppid=1, sid=900002, pgid=900002, token=self.job["id"])}
        job = dict(self.job, owner_pid=10, owner_start=100., guardian_pid=11, guardian_start=100.)
        with patch.object(monitor.Path, "iterdir", side_effect=lambda: [Path(str(p)) for p in records]), \
             patch.object(monitor, "_record", side_effect=lambda pid, **_: records.get(pid)), \
             patch.object(monitor, "alive", side_effect=lambda pid, start: pid in records), \
             patch.object(monitor, "identity_gone", side_effect=lambda pid, start=None: pid not in (900001, 900002)):
            first = monitor.snapshot(job, metadata=False)
            self.assertTrue(first["ownership_complete"])
            records[900002].update(token=None, exe=None, cmdline=None, cwd=None)
            again = monitor.snapshot(job, metadata=False)
            self.assertTrue(again["complete"])
            self.assertIn(900002, {r["pid"] for r in again["processes"]})
            records.pop(900002)
            missing = monitor.snapshot(job, metadata=False)
            self.assertFalse(missing["ownership_complete"])
            self.assertEqual(job["_known"]["900002"], 100.)
            self.assertEqual(missing["ownership_gaps"]["identities"], [900002])

    def test_numeric_record_never_reads_optional_metadata_but_retains_token(self):
        with patch.object(monitor.os, "readlink", side_effect=AssertionError("Optional link query forbidden")), \
             patch.object(monitor.Path, "read_bytes", return_value=(monitor.TOKEN+"=orphan-token\0").encode()) as reads:
            record = monitor._record(os.getpid(), metadata=False)
        self.assertEqual(record["token"], "orphan-token")
        self.assertTrue(record["token_readable"])
        self.assertEqual(reads.call_count, 1)
        self.assertTrue(reads.call_args is not None)
        self.assertEqual([record[k] for k in ("exe", "cwd", "cmdline")], [None, None, None])
        with patch.object(monitor, "_fields", side_effect=PermissionError("Unreadable stat")):
            self.assertFalse(monitor.identity_gone(os.getpid(), 1.))

    def test_watch_worker_exit_with_protected_metadata_gaps_is_normal(self):
        self.job.update(owner_pid=10, owner_start=100., guardian_pid=11, guardian_start=100.)
        monitor.atomic_json(self.owned, self.job)
        records = {p: self.record(p, pgid=p, sid=p) for p in (10, 11)}
        for record in records.values():
            record.update(exe=None, cmdline=None, cwd=None)
        forbidden = Mock(side_effect=AssertionError("No GPU, memory query, tracing or signals expected"))
        with patch.object(monitor.Path, "iterdir", return_value=[Path(str(p)) for p in records]), \
             patch.object(monitor, "_record", side_effect=records.get), \
             patch.object(monitor, "alive", side_effect=lambda pid, start: pid in records and start == 100.), \
             patch.object(monitor, "query_gpu", forbidden), patch.object(monitor.subprocess, "Popen", forbidden), \
             patch.object(monitor, "_signal", forbidden), patch.object(monitor.os, "killpg", forbidden):
            event = monitor.watch(self.owned, self.auth, gpu_query=forbidden, memory_query=forbidden)
        forbidden.assert_not_called()
        self.assertIsNone(event)
        self.assertFalse((self.output / "hard_event.json").exists())
        self.assertFalse((self.output / "job_event.json").exists())
        self.assertTrue(monitor.read_json(self.output / f"cleanup-observation-{os.getpid()}.json")["verified"])
        self.assertFalse((self.output / "resource.json").exists())

    def test_real_cpu_worker_zombie_guardian_exit_and_final_parent_census(self):
        def reap(process):
            (self.output / "stop-monitor").touch()
            if process.stdin and not process.stdin.closed:
                process.stdin.close()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=2)

        worker = subprocess.Popen([sys.executable, "-B", "-c", "import sys; sys.stdin.buffer.read(1)"],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
            env={**os.environ, monitor.TOKEN: "cpu-teardown-" + self.output.name, "CUDA_VISIBLE_DEVICES": ""})
        self.addCleanup(reap, worker)
        start = monitor.process_start(worker.pid)
        job = dict(self.job, id="cpu-teardown-" + self.output.name, pid=worker.pid,
                   process_start=start, started_clock=start)
        job.pop("guardian_pid")
        job.pop("guardian_start")
        monitor.atomic_json(self.owned, job)
        monitor.atomic_json(self.auth, self.rules)
        code = (
            "import sys,time\n"
            "from scripts import research_monitor as m\n"
            "def forbidden(*a,**kw): raise AssertionError('Real tools/GPU forbidden')\n"
            "m.query_gpu = m.subprocess.Popen = forbidden\n"
            "event=m.watch(sys.argv[1],sys.argv[2],\n"
            " gpu_query=lambda job:dict(devices=[dict(used_bytes=0,total_bytes=8*m.GIB,\n"
            " free_bytes=8*m.GIB,temperature_c=40,ecc_uncorrected=[None,0])]),\n"
            " memory_query=lambda:dict(available_bytes=16*m.GIB),\n"
            " sleep=lambda seconds:time.sleep(min(.01,seconds)))\n"
            "raise SystemExit(event is not None)\n")
        guardian = subprocess.Popen([sys.executable, "-B", "-c", code, str(self.owned), str(self.auth)],
            cwd=monitor.ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, start_new_session=True,
            env={k: v for k, v in os.environ.items() if k != monitor.TOKEN})
        self.addCleanup(guardian.stderr.close)
        self.addCleanup(reap, guardian)
        job.update(guardian_pid=guardian.pid, guardian_start=monitor.process_start(guardian.pid))
        deadline = time.monotonic() + 5
        while not (self.output / "resource.json").exists():
            self.assertIsNone(guardian.poll(), "CPU guardian exited before its first fake-resource sample")
            self.assertLess(time.monotonic(), deadline)
            time.sleep(.01)
        lease = monitor.read_json(self.output / "resource.json")
        self.assertTrue(lease["guardian_ready"] and lease["ownership_complete"])
        worker.stdin.close()
        _, stderr = guardian.communicate(timeout=5)
        self.assertEqual(guardian.returncode, 0, stderr.decode(errors="replace"))
        self.assertEqual(monitor._fields(worker.pid)[0], "Z")
        self.assertFalse(monitor.alive(worker.pid, start))
        self.assertEqual(worker.wait(timeout=2), 0)
        self.assertTrue(monitor.cleanup(job, timeout_s=2))
        self.assertEqual(job["_known"], {})
        self.assertEqual(job["_aux"], {})
        for pid in (guardian.pid, os.getpid()):
            observation = monitor.read_json(self.output / f"cleanup-observation-{pid}.json")
            self.assertTrue(observation["verified"])
            self.assertFalse(any(r["role"] in ("member", "aux") for r in observation["census"]["processes"]))
        self.assertFalse((self.output / "hard_event.json").exists())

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
