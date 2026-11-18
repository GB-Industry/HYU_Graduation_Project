"""CPU-only memfd/kernel-lock and guardian fault tests; no real GPU queries."""
import copy
import fcntl
import multiprocessing
import os
from pathlib import Path
import signal
import subprocess
import time
import unittest
from unittest.mock import Mock, patch

from scripts import research_safety as safety


class ResearchSafetyTests(unittest.TestCase):
    def setUp(self):
        self.ctx = multiprocessing.get_context("fork")
        self.job = dict(id="cpu-job", nonce="fresh-session", authorization_id="cpu-auth",
            boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            pid=900001, process_start=100., owner_pid=os.getpid(), owner_start=safety.monitor.process_start(os.getpid()),
            deadline_ns=safety.clock_ns() + 60_000_000_000, output="/tmp/opencode")
        self.rules = dict(schema="research_local_v2", authorization_id="cpu-auth")
        self.device = dict(used_bytes=safety.GIB, total_bytes=8 * safety.GIB, free_bytes=7 * safety.GIB,
                           temperature_c=40, ecc_uncorrected=[None, 0])
        self.channels = []
        self.addCleanup(lambda: [c.close() for c in self.channels])

    def channel(self, size=1024**2):
        channel = safety.Channel.create(size)
        self.channels.append(channel)
        return channel

    def reader(self, channel):
        fd = channel.readonly_fd()
        try:
            reader = safety.Channel(fd)
        finally:
            os.close(fd)
        self.channels.append(reader)
        return reader

    def tree(self, job):
        return dict(id=job["id"], pid=job["pid"], process_start=job["process_start"], boot_id=job["boot_id"],
            rss_bytes=1024, cpu_s=1., ownership_complete=True, complete=False,
            processes=[dict(pid=job["pid"], process_start=job["process_start"], role="member",
                            exe=None, cmdline=None, cwd=None)])

    def sample(self, job=None, query=None):
        with patch.object(safety.monitor, "snapshot", side_effect=self.tree), \
             patch.object(safety, "memory_snapshot", return_value=dict(available_bytes=16 * safety.GIB)):
            return safety.sample(job or self.job, self.rules,
                gpu_query=query or (lambda job: dict(devices=[copy.deepcopy(self.device)])))

    def control(self, state="RUN", **extra):
        now = safety.clock_ns()
        return dict(safety._identity(self.job), schema="research_control_v2", state=state,
                    owner_tick_ns=now, deadline_ns=self.job["deadline_ns"], diag_pid=0, diag_start=0,
                    **((dict(active_exit_ns=now) if state == "STOP" else {}) | extra))

    def reap(self, process):
        if process.is_alive():
            process.kill()
        process.join(2)
        self.assertFalse(process.is_alive())

    def test_kernel_readonly_sealed_size_and_overflow_preserves_previous(self):
        writer = self.channel(128)
        reader = self.reader(writer)
        writer.write({"sequence": 1})
        self.assertFalse(safety.fd_capabilities(reader.fd)["writable"])
        with self.assertRaises(OSError):
            os.pwrite(reader.fd, b"bad", 0)
        with self.assertRaises(OSError):
            os.ftruncate(writer.fd, 129)
        with self.assertRaises(OSError):
            os.ftruncate(writer.fd, 127)
        with self.assertRaises(safety.ChannelOverflowError):
            writer.write({"payload": "x" * 200})
        self.assertEqual(reader.read(), {"sequence": 1})

    def test_inherited_readers_reopen_independent_open_file_descriptions(self):
        writer = self.channel()
        first = self.reader(writer)
        second = self.reader(first)
        fcntl.flock(first.fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        fcntl.flock(second.fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        fcntl.flock(second.fd, fcntl.LOCK_UN)
        with self.assertRaises(safety.BusyError):
            writer.write({"test": 1})
        fcntl.flock(first.fd, fcntl.LOCK_UN)
        writer.write({"test": 2})

    def test_concurrent_process_readers_and_writer_never_observe_torn_json(self):
        writer = self.channel()
        writer.write(dict(sequence=0, payload="0" * 8000))
        inherited = writer.readonly_fd()
        self.addCleanup(os.close, inherited)
        results = self.ctx.Queue()

        def read_many():
            reader = safety.Channel(inherited)
            try:
                count = 0
                for _ in range(150):
                    try:
                        value = reader.read()
                        if value["payload"] != str(value["sequence"]) * 8000:
                            raise AssertionError("Torn payload")
                        count += 1
                    except safety.BusyError:
                        continue
                results.put(count)
            except BaseException as exc:
                results.put(repr(exc))
            finally:
                reader.close()

        readers = [self.ctx.Process(target=read_many) for _ in range(3)]
        for process in readers:
            process.start()
            self.addCleanup(self.reap, process)
        for sequence in range(1, 150):
            try:
                writer.write(dict(sequence=sequence, payload=str(sequence) * 8000))
            except safety.BusyError:
                continue
        for _ in readers:
            result = results.get(timeout=5)
            self.assertIsInstance(result, int, result)
            self.assertGreater(result, 0)
        results.close()
        results.join_thread()

    def test_sigstopped_exclusive_writer_is_bounded_busy_and_cannot_renew_sample(self):
        writer = self.channel()
        record = self.sample()
        record["publish_ns"] = safety.clock_ns()
        writer.write(record)
        reader = self.reader(writer)

        def lock_and_stop():
            fcntl.flock(writer.fd, fcntl.LOCK_EX)
            os.kill(os.getpid(), signal.SIGSTOP)

        child = self.ctx.Process(target=lock_and_stop)
        child.start()
        self.addCleanup(self.reap, child)
        _, status = os.waitpid(child.pid, os.WUNTRACED)
        self.assertTrue(os.WIFSTOPPED(status))
        begin = time.monotonic()
        with self.assertRaises(safety.BusyError):
            reader.read()
        self.assertLess(time.monotonic() - begin, .1)
        self.assertFalse(safety.validate_sample(record, self.job,
            now_ns=record["sample_begin_ns"] + safety.LEASE_NS))
        # The fork inherited the writer OFD; explicitly unlock after terminating it.
        child.kill()
        child.join(2)
        fcntl.flock(writer.fd, fcntl.LOCK_UN)

    def test_metadata_optional_many_identities_and_query_rss_is_mandatory(self):
        def query(job):
            tree = self.tree(job)
            tree["processes"] += [dict(pid=p, process_start=100., role="aux") for p in range(910000, 910600)]
            tree["rss_bytes"] = 8 * safety.GIB + 1
            return dict(devices=[self.device], tree=tree)

        healthy = self.sample()
        self.assertTrue(healthy["mandatory_valid"])
        unsafe = self.sample(query=query)
        self.assertTrue(unsafe["unsafe_resources"])
        self.assertEqual(len(unsafe["owned"]), 601)
        self.assertEqual(unsafe["good_sequence"], healthy["good_sequence"])

    def test_failed_loops_do_not_renew_good_sequence_or_begin(self):
        healthy = self.sample()

        def failure(job):
            job.setdefault("_aux", {})["900002"] = 101.
            raise RuntimeError("fake driver stalled")

        for _ in range(3):
            failed = self.sample(query=failure)
            self.assertFalse(failed["mandatory_valid"])
            self.assertEqual(failed["good_sequence"], healthy["good_sequence"])
            self.assertEqual(failed["last_good_sample_begin_ns"], healthy["sample_begin_ns"])
            self.assertEqual(failed["phase"], "gpu")
            self.assertIn(dict(pid=900002, process_start=101., role="aux"), failed["owned"])
        self.assertEqual(failed["failure_count"], 3)
        self.assertEqual(self.sample()["good_sequence"], healthy["good_sequence"] + 1)
        samples, control = self.channel(), self.channel()
        now = [safety.clock_ns()]
        job = {k: v for k, v in self.job.items() if not k.startswith("_")}
        with patch.object(safety, "clock_ns", side_effect=lambda: now[0]), \
             patch.object(safety.time, "sleep", side_effect=lambda seconds: now.__setitem__(0, now[0] + int(seconds * 1e9))), \
             patch.object(safety.Channel, "read", side_effect=self.control), \
             patch.object(safety.monitor, "alive", return_value=True), \
             patch.object(safety.monitor, "snapshot", side_effect=self.tree), \
             patch.object(safety, "memory_snapshot", return_value=dict(available_bytes=16 * safety.GIB)), \
             patch.object(safety, "query_gpu", side_effect=RuntimeError("fake driver stalled")), \
             patch.object(safety, "stop_owned", return_value=(True, {})):
            event = safety.run_sampler(samples.fd, self.reader(control).fd, job, self.rules)
        self.assertEqual(event["class"], "supervision_lost")
        self.assertEqual(samples.read()["last_good_sample_begin_ns"], 0)
        self.assertEqual(samples.read()["good_sequence"], 0)

    def test_freshness_uses_original_begin_and_rejects_nonce_identity_replay(self):
        record = self.sample()
        record["publish_ns"] = record["sample_end_ns"] + 11_000_000_000
        now = record["publish_ns"]
        self.assertTrue(safety.validate_sample(record, self.job, now_ns=now))
        self.assertFalse(safety.validate_sample(record, self.job, now_ns=record["sample_begin_ns"] + safety.LEASE_NS))
        self.assertFalse(safety.validate_sample(record, self.job, now_ns=now, after_sequence=record["good_sequence"]))
        for key in safety.IDENTITY:
            changed = dict(record, **{key: "wrong"})
            self.assertFalse(safety.validate_sample(changed, self.job, now_ns=now), key)
        job = copy.deepcopy(self.job)

        def changed_identity(job):
            job["nonce"] = "wrong"
            return dict(devices=[self.device])

        self.assertFalse(self.sample(job, changed_identity)["mandatory_valid"])
        self.assertEqual(job["_good_sequence"], record["good_sequence"])

    def test_gpu_query_absolute_cached_bounded_and_live_query_accounted(self):
        query = Mock(pid=900002, returncode=0, stdout=Mock())
        query.communicate.return_value = ("1024, 8192, 7168, 40, N/A, 0\n", None)
        query.poll.return_value = 0
        self.job["_discovery"] = Mock()
        with patch.object(safety.subprocess, "Popen", return_value=query) as popen, \
             patch.object(safety.monitor, "snapshot", side_effect=self.tree), \
             patch.object(safety.monitor, "process_start", return_value=100.):
            self.assertEqual(safety.query_gpu(self.job)["devices"], [self.device])
            self.assertEqual(popen.call_args.args[0][0], "/usr/bin/nvidia-smi")
            self.assertLessEqual(query.communicate.call_args.kwargs["timeout"], 2)
            self.assertEqual(self.job["_aux"]["900002"], 100.)
            self.job["_discovery"].assert_called_once()
            query.poll.return_value = None
            query.communicate.side_effect = subprocess.TimeoutExpired("FAKE", 2)
            with self.assertRaises(subprocess.TimeoutExpired):
                safety.query_gpu(self.job)
            query.kill.assert_called_once()
            self.assertLessEqual(query.wait.call_args.kwargs["timeout"], .2)

    def test_sampler_unsafe_kills_before_terminal_publication(self):
        for available, rss in ((7 * safety.GIB, 1024), (16 * safety.GIB, 8 * safety.GIB + 1)):
            query = Mock(side_effect=AssertionError("Unsafe CPU state must not wait for a driver query"))
            with patch.object(safety.monitor, "snapshot", return_value=dict(self.tree(self.job), rss_bytes=rss)), \
                 patch.object(safety, "memory_snapshot", return_value=dict(available_bytes=available)):
                self.assertTrue(safety.sample(self.job, self.rules, query)["unsafe_resources"])
            query.assert_not_called()
        for key, value in (("used_bytes", 5 * safety.GIB + 1), ("free_bytes", safety.GIB - 1),
                           ("temperature_c", 83), ("ecc_uncorrected", [None, 1])):
            device = dict(self.device, **{key: value})
            self.assertTrue(self.sample(query=lambda job: dict(devices=[device]))["unsafe_resources"])
        samples, control = self.channel(), self.channel()
        control.write(self.control())
        control_reader = self.reader(control)
        order = []
        original = safety.Channel.write

        def written(channel, record):
            if record.get("event"):
                order.append("publish")
            return original(channel, record)

        with patch.object(safety.monitor, "alive", return_value=True), \
             patch.object(safety, "sample", return_value=dict(unsafe_resources=True, owned=[])), \
             patch.object(safety, "stop_owned", side_effect=lambda *a: (order.append("kill") or True, {})), \
             patch.object(safety.Channel, "write", new=written):
            event = safety.run_sampler(samples.fd, control_reader.fd, self.job, self.rules)
        self.assertEqual(order, ["publish", "kill", "publish"])
        self.assertEqual(samples.read()["phase"], "stopped")
        self.assertEqual(event["class"], "unsafe_resources")
        self.assertTrue(event["hard"])

    def test_owner_death_deadline_and_stale_owner_classification(self):
        for fault, classification, hard in (("death", "recoverable_launcher_lost", False),
                ("deadline", "recoverable_deadline", False), ("stale", "supervision_lost", True)):
            samples, control = self.channel(), self.channel()
            command = self.control()
            if fault == "deadline":
                self.job["deadline_ns"] = command["deadline_ns"] = safety.clock_ns() - 1
            elif fault == "stale":
                self.job["deadline_ns"] = command["deadline_ns"] = safety.clock_ns() + 60_000_000_000
                command["owner_tick_ns"] -= safety.LEASE_NS + 1
            control.write(command)
            with patch.object(safety.monitor, "alive", return_value=fault != "death"), \
                 patch.object(safety, "stop_owned", return_value=(True, {})):
                event = safety.run_sampler(samples.fd, self.reader(control).fd, self.job, self.rules)
            self.assertEqual((event["class"], event["hard"]), (classification, hard))

    def test_sampler_adjudicates_expiry_before_worker_death_stop_and_inflight_stop(self):
        for exit_mode in ("worker", "stop", "inflight_worker", "inflight_stop", "inflight_stop_late_valid"):
            for age in (safety.LEASE_NS-1, safety.LEASE_NS, safety.LEASE_NS+1):
                with self.subTest(exit_mode=exit_mode, age=age):
                    samples, control = self.channel(), self.channel()
                    now, running, queries = [100_000_000_000], [True], []
                    def exit_active():
                        now[0] = 100_000_000_000+age
                        if "stop" in exit_mode:
                            control.write(self.control(state="STOP"))
                        else:
                            running[0] = False
                            control.write(self.control())
                    def query(job):
                        queries.append(now[0])
                        if len(queries) == 1:
                            return dict(devices=[copy.deepcopy(self.device)])
                        exit_active()
                        if "stop" in exit_mode:
                            now[0] += 1_000_000_000  # Query returns after P's active boundary.
                        if exit_mode.endswith("late_valid"):
                            return dict(devices=[copy.deepcopy(self.device)])
                        raise RuntimeError("Driver query failed")
                    def sleep(seconds):
                        if not running[0] or "active_exit_ns" in control.read():
                            return
                        if exit_mode.startswith("inflight"):
                            now[0] = 100_000_000_000+safety.LEASE_NS-1_000_000_000
                            control.write(self.control())
                        else:
                            exit_active()
                    def cleanup(*args):
                        now[0] += 30_000_000_000
                        return True, {}
                    with patch.object(safety, "clock_ns", side_effect=lambda: now[0]), \
                            patch.object(safety.time, "sleep", side_effect=sleep), \
                            patch.object(safety.monitor, "alive", side_effect=lambda pid, start: pid != self.job["pid"] or running[0]), \
                            patch.object(safety.monitor, "snapshot", side_effect=self.tree), \
                            patch.object(safety, "memory_snapshot", return_value=dict(available_bytes=16*safety.GIB)), \
                            patch.object(safety, "query_gpu", side_effect=query), \
                            patch.object(safety, "stop_owned", side_effect=cleanup):
                        control.write(self.control())
                        event = safety.run_sampler(samples.fd, self.reader(control).fd, self.job, self.rules)
                    terminal = samples.read()
                    self.assertTrue(terminal["cleanup_complete"])
                    if age >= safety.LEASE_NS:
                        self.assertEqual((event["class"], event["hard"]), ("supervision_lost", True))
                        self.assertTrue(terminal["event"]["hard"])
                    else:
                        self.assertIsNone(event)
                        self.assertIsNone(terminal["event"])

    def test_gated_stop_is_not_admission_but_forwarded_run_cannot_be_missed(self):
        for admitted in (False, True):
            with self.subTest(admitted=admitted):
                samples, control = self.channel(), self.channel()
                now = [100_000_000_000]
                def stop(seconds):
                    now[0] += safety.LEASE_NS
                    control.write(self.control(state="STOP", verified_sample_sequence=int(admitted)))
                with patch.object(safety, "clock_ns", side_effect=lambda: now[0]), \
                        patch.object(safety.time, "sleep", side_effect=stop), \
                        patch.object(safety.monitor, "alive", return_value=True), \
                        patch.object(safety.monitor, "snapshot", side_effect=self.tree), \
                        patch.object(safety, "memory_snapshot", return_value=dict(available_bytes=16*safety.GIB)), \
                        patch.object(safety, "query_gpu", return_value=dict(devices=[self.device])), \
                        patch.object(safety, "stop_owned", return_value=(True, {})):
                    control.write(self.control(state="GATED"))
                    event = safety.run_sampler(samples.fd, self.reader(control).fd, self.job, self.rules)
                if admitted:
                    self.assertEqual((event["class"], event["hard"]), ("supervision_lost", True))
                else:
                    self.assertIsNone(event)

    def test_stop_requires_a_bounded_active_exit_timestamp(self):
        command = self.control(state="STOP")
        self.assertEqual(safety._control(command, self.job), command)
        for boundary in (None, False, 0, -1, command["owner_tick_ns"]+1):
            with self.subTest(boundary=boundary), self.assertRaisesRegex(ValueError, "active-exit"):
                safety._control(command | dict(active_exit_ns=boundary), self.job)

    def test_optional_diagnostics_pause_cannot_block_ram_sampling(self):
        samples, control, progress, events = [self.channel() for _ in range(4)]
        control.write(self.control(diagnostic_delay_s=25))
        ro = [self.reader(c) for c in (samples, control, progress)]
        diagnostic = self.ctx.Process(target=safety.run_diagnostics,
            args=(*(r.fd for r in ro), events.fd, self.job, self.rules))
        diagnostic.start()
        self.addCleanup(self.reap, diagnostic)
        end = time.monotonic() + 5
        while True:
            try:
                self.assertGreater(events.read()["diag_tick_ns"], 0)
                break
            except ValueError:
                if time.monotonic() >= end:
                    self.fail("D did not publish its initial RAM heartbeat")
                time.sleep(.01)
        initial = events.read()["diag_tick_ns"]

        def guardian():
            with patch.object(safety.monitor, "alive", return_value=True), \
                 patch.object(safety.monitor, "snapshot", side_effect=self.tree), \
                 patch.object(safety, "memory_snapshot", return_value=dict(available_bytes=16 * safety.GIB)), \
                 patch.object(safety, "query_gpu", side_effect=lambda job: dict(devices=[self.device])), \
                 patch.object(safety, "stop_owned", return_value=(True, {})):
                safety.run_sampler(samples.fd, ro[1].fd, self.job, self.rules)

        sampler = self.ctx.Process(target=guardian)
        sampler.start()
        self.addCleanup(self.reap, sampler)
        end, sequence = time.monotonic() + 5, 0
        while sequence < 4:
            try:
                record = ro[0].read()
                if safety.validate_sample(record, self.job, after_sequence=sequence):
                    sequence = record["good_sequence"]
            except (ValueError, safety.BusyError):
                pass
            if time.monotonic() >= end:
                self.fail("G did not advance fresh mandatory samples during D's pause")
            time.sleep(.01)
        self.assertEqual(events.read()["diag_tick_ns"], initial)
        control.write(self.control(state="STOP"))
        sampler.join(3)
        self.assertEqual(sampler.exitcode, 0)

    def test_stop_signals_cached_members_before_any_census_or_file_read(self):
        order = []
        job = dict(self.job, _known={"900002": 101.}, _aux={"900003": 102.}, diag_pid=900004)
        records = [dict(pid=900004, process_start=103., role="aux")]

        def census(job):
            self.assertEqual({pid for pid, _ in order}, {900001, 900002, 900003})
            return dict(self.tree(job), processes=[])

        with patch.object(safety.monitor, "_signal", side_effect=lambda pid, start, sig: order.append((pid, start))), \
             patch.object(safety.monitor, "alive", return_value=False), \
             patch.object(safety.monitor, "snapshot", side_effect=census), \
             patch.object(safety.monitor, "read_json", side_effect=AssertionError("No disk cleanup records")):
            verified, summary = safety.stop_owned(job, records)
        self.assertTrue(verified)
        self.assertTrue(summary["verified"])

        def reap(process):
            if process.poll() is None:
                process.kill()
            process.wait(timeout=2)

        worker, detached, unrelated = [subprocess.Popen(["/usr/bin/sleep", "60"], start_new_session=True) for _ in range(3)]
        for process in (worker, detached, unrelated):
            self.addCleanup(reap, process)
        job = dict(self.job, pid=worker.pid, process_start=safety.monitor.process_start(worker.pid))
        records = [dict(pid=detached.pid, process_start=safety.monitor.process_start(detached.pid), role="member")]
        verified, summary = safety.stop_owned(job, records, timeout_s=2)
        self.assertTrue(verified, summary)
        worker.wait(timeout=2)
        detached.wait(timeout=2)
        self.assertIsNone(unrelated.poll())


if __name__ == "__main__":
    unittest.main()
