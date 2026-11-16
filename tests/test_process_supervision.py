"""CPU synthetic process trees only; all generated state stays in /tmp/opencode.

The subprocess entrypoints below emulate the NEW Stage1 hooks without reserving
any ledger job, importing an engine, querying a GPU, or spending campaign quota.
"""
import copy
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import process_supervision as p

SCRIPT = str(Path(__file__).resolve())
PYTHON = str(Path(sys.executable).absolute())
SLEEP = str(Path("/usr/bin/sleep").resolve())


def rule(argv, phases=None):
    return dict(modes=["synthetic"], phases=phases or p.PHASES, argv=argv)


def policy():
    own = p.process_identity(os.getpid())
    return p.supervision_policy(dict(
        launcher=p.tool_pin(PYTHON, "launcher", [rule(own["cmdline"])]),
        worker=p.tool_pin(PYTHON, "worker", [rule([PYTHON, "-B", SCRIPT, "--worker", "{authorization}"])]),
        guardian=p.tool_pin(PYTHON, "guardian", [rule([PYTHON, "-B", SCRIPT, "--guardian", "{authorization}"])]),
        tracer=p.tool_pin("/usr/bin/strace", "tracer"),
        compiler=p.tool_pin(SLEEP, "compiler", [rule([SLEEP, "0.6"], ["compile"]),
            rule([SLEEP, "--version"], ["compile"])])))


class SyntheticBase(p.stage.Supervisor):
    """Reuse real tree ownership/cleanup, but no account, ledger or campaign."""
    def __init__(self, directory, authorization):
        self.directory, self.authorization = Path(directory), Path(authorization)
        self.rules = p._json(authorization)
        self._known = {}

    def get(self, identity):
        job = p._json(self.directory / identity / "live.json")
        if job["id"] != identity:
            raise AssertionError("Wrong synthetic job")
        return job

    def memory(self, **kwargs):
        return dict(status="synthetic_cpu", cgroups="recorded_per_process")

    def record_hard_stop(self, identity, error):
        path = self.directory / identity / "stop.json"
        if not path.exists():
            p._write(path, dict(error=str(error)), exclusive=True)

    def watch(self, identity, cached=None):
        job = cached
        try:
            while p.stage.base.alive(job["pid"], job["process_start"]):
                self.usage(job)
                if self.supervision_sample(job) is False:
                    return
                if self.rules["case"] in ("known_short", "short_rusage") and not (Path(job["output"]) / "short-window.json").exists():
                    p._write(Path(job["output"]) / "short-window.json", dict(ready=True), exclusive=True)
                    time.sleep(.4)  # Tracer runs while /proc sampling intentionally misses the helper.
                time.sleep(.02)
        except BaseException as exc:
            self.cleanup(job)
            self.record_hard_stop(identity, exc)


class SyntheticSupervisor(p.ProcessSupervisionMixin, SyntheticBase):
    pass


def child_entry(kind, authorization):
    rules = p._json(authorization)
    supervisor = SyntheticSupervisor(rules["directory"], authorization)
    identity = rules["identity"]
    if kind == "--guardian":
        supervisor.watch(identity, supervisor.get(identity))
        return
    job = supervisor.get(identity)
    supervisor.prepare_worker(job)
    job = supervisor.get(identity)
    deadline = time.monotonic() + 8
    while not (Path(job["output"]) / "completed-sample.json").exists():
        if time.monotonic() > deadline:
            raise RuntimeError("Synthetic worker never received native readiness")
        time.sleep(.01)
    supervisor.supervision_check(job)
    p._write(Path(job["output"]) / "ready.json", dict(pid=os.getpid()), exclusive=True)
    supervisor.phase({key: job[key] for key in ("id", "output", "config")}, "compile")
    time.sleep(.15)
    case = rules["case"]
    short = case in ("known_short", "short_rusage", "serial_short")
    if case in ("known_short", "short_rusage"):
        while not (Path(job["output"]) / "short-window.json").exists():
            if time.monotonic() > deadline:
                raise RuntimeError("Synthetic short-helper sampling window unavailable")
            time.sleep(.005)
    children = []
    if case != "idle":
        executable = "/usr/bin/true" if case == "unknown_short" else PYTHON if case == "unknown_live" else SLEEP
        argv = ([executable] if case == "unknown_short" else
            [PYTHON, "-B", "-c", "import time; time.sleep(5)"] if case == "unknown_live" else
            [SLEEP, "--version"] if short else
            [SLEEP, "0.7" if case == "wrong_args" else "0.6"])
        # Native posix_spawn, with no Python Popen hook involved in capture.
        children.append(os.posix_spawn(executable, argv, os.environ))
        if case == "overlap":
            children.append(os.posix_spawn(executable, argv, os.environ))
    if short:
        for child in children:
            if case == "short_rusage":
                os.wait4(child, 0)
            else:
                os.waitpid(child, 0)
        children.clear()
        if case == "serial_short":
            for _ in range(9):
                child = os.posix_spawn(SLEEP, [SLEEP, "--version"], os.environ)
                os.waitpid(child, 0)
    until = time.monotonic() + 1.1
    while time.monotonic() < until:
        supervisor.supervision_check(job)
        time.sleep(.03)
    for child in children:
        os.waitpid(child, 0)
    p._write(Path(job["output"]) / "done.json", dict(ok=True), exclusive=True)
    time.sleep(.1)


class ProcessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pins = policy()

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="process-proof-", dir="/tmp/opencode")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.identity = uuid.uuid4().hex
        self.output = self.root / self.identity
        self.output.mkdir()
        self.authorization = self.root / "authorization.json"
        self.rules = dict(supervision_policy=copy.deepcopy(self.pins), directory=str(self.root),
            identity=self.identity, case="idle", unit_test_only=True, max_workers=1,
            max_application_processes=2, aggregate_cpu_tree_rss_bytes=1024**3)
        p._write(self.authorization, self.rules, exclusive=True)
        self.supervisor = SyntheticSupervisor(self.root, self.authorization)
        own = p.process_identity(os.getpid())
        self.job = dict(id=self.identity, output=str(self.output), config=dict(mode="synthetic"),
            pid=os.getpid(), process_start=own["process_start"], started_clock=p.clock(),
            owner_pid=os.getpid(), owner_start=own["process_start"], boot_id=p.stage.base.boot(),
            watchdog_pid=os.getpid(), watchdog_start=own["process_start"], runtime_cap_s=12)

    def phases(self):
        event = dict(job=self.identity, pid=self.job["pid"], process_start=self.job["process_start"],
            sequence=1, name="compile", clock=p.clock(), wall_time=1000.)
        p._append(self.output / "phase-events.jsonl", event, p.BOUNDS["phase_bytes"])

    def trace(self, contents, pid=None):
        path = self.output / ("process-trace." + str(pid or self.job["pid"]))
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        try:
            os.write(fd, contents.encode("ascii"))
        finally:
            os.close(fd)
        return path

    def monitor(self, *, native=False):
        """Exact CPU-only proc/query doubles; never executes the query stub."""
        path = self.root / "nvidia-smi"
        p._write(path, dict(synthetic="never execute"), exclusive=True)
        path.chmod(0o700)
        command = [str(path), "--synthetic-exact-query"]
        self.supervisor.process_policy["tools"]["query"] = p.tool_pin(path, "query", [rule(command)])
        job = self.job | dict(owner_pid=11, owner_start=11., pid=12, process_start=12., watchdog_pid=13, watchdog_start=13.)
        template = p.process_identity(os.getpid())
        commands = {11: self.pins["tools"]["launcher"]["rules"][0]["argv"],
            12: [PYTHON, "-B", SCRIPT, "--worker", str(self.authorization)],
            13: [PYTHON, "-B", SCRIPT, "--guardian", str(self.authorization)],
            14: ["/usr/bin/strace", "--synthetic-exact-trace"], 15: command}
        records = {}
        for pid, role in ((11, "launcher"), (12, "worker"), (13, "guardian"), (14, "tracer"), (15, "query")):
            pin = self.supervisor.process_policy["tools"][role]
            records[pid] = copy.deepcopy(template) | dict(pid=pid, process_start=float(pid), ppid=11 if pid in (12, 13) else 13,
                pgid=12 if pid == 12 else 13, sid=12 if pid == 12 else 13, token=self.identity if pid == 12 else None,
                exe=pin["path"], exe_stat=pin["stat"], cmdline=commands[pid], rss_bytes=pid * 10, classification=role)
        processes = {pid: SimpleNamespace(pid=pid) for pid in records}
        tree = SimpleNamespace(job=job, records=records, processes=processes, application=[12],
            nodes={12: dict(pid=12, thread=False, exited=False, classification="worker", tgid=12)},
            errors=set(), path=path, command=command, template=template)
        def children(pid):
            ids = ([12, 13, 14] if pid == 11 else [14])
            ids += [n for n in tree.application if n != 12]
            if self.supervisor._monitor_query is not None:
                ids.append(self.supervisor._monitor_query[0].pid)
            return [processes[n] for n in ids]
        processes[11].children = lambda recursive=False: children(11)
        processes[13].children = lambda recursive=False: children(13)
        tree.state = self.supervisor._state(job)
        tree.state.update(tracer=SimpleNamespace(pid=14, args=commands[14], poll=lambda: None), tracer_start=14.)
        p._write(self.output / "process-trace-stderr", {})
        self.supervisor._monitor_query = None
        def identity(pid):
            if pid in tree.errors:
                raise PermissionError("synthetic fresh proc/RSS failure")
            return copy.deepcopy(records[pid])
        self.enterContext(patch("psutil.Process", side_effect=lambda pid: processes[pid]))
        self.enterContext(patch.object(self.supervisor, "members", side_effect=lambda job, exhaustive=False:
            [processes[n] for n in tree.application]))
        self.enterContext(patch.object(self.supervisor, "_phases", return_value=[dict(name="compile", wall_time=0.)]))
        self.enterContext(patch.object(p, "process_identity", side_effect=identity))
        self.enterContext(patch.object(p.stage.base, "alive", side_effect=lambda pid, start:
            pid in records and records[pid]["process_start"] == start))
        if not native:
            self.enterContext(patch.object(self.supervisor, "_native", side_effect=lambda *a, **k: tree.nodes))
        return tree

    def compiler_record(self, tree, pid=16, *, preexec=False):
        record = copy.deepcopy(tree.records[12])
        record.update(pid=pid, process_start=float(pid), ppid=12, pgid=12, sid=12, token=self.identity,
            creation_time_utc_bounds=[1000.1, 1000.100001], first_observed_clock=p.clock(), last_observed_clock=p.clock(),
            first_observed_time_utc=1000.15, last_observed_time_utc=1000.15, sample_start_wall=1000.15,
            rss_bytes=160)
        if not preexec:
            record.update(exe=SLEEP, exe_stat=self.pins["tools"]["compiler"]["stat"], cmdline=[SLEEP, "0.6"],
                sample_start_wall=1000.25, last_observed_time_utc=1000.25)
        tree.records[pid] = record
        tree.processes[pid] = SimpleNamespace(pid=pid)
        tree.application.append(pid)
        return record

    def compiler_trace(self, tree, *, ended=False):
        self.trace('1000.1 fork() = 16 <0.000001>\n', 12)
        text = '1000.2 execve("/usr/bin/sleep", ["/usr/bin/sleep", "0.6"], 0x0) = 0 <0.000001>\n'
        if ended:
            text += '1000.3 exit_group(0) = ?\n1000.4 +++ exited with 0 +++\n'
        self.trace(text, 16)
        tree.state["trace"] = p.NativeTrace(self.output, 12)

    def bounded_sinks(self):
        sink = SimpleNamespace(bytes={}, counts={}, max_snapshot=0, latest=None)
        def append(path, value, maximum, line_max=p.BOUNDS["json_bytes"]):
            size = len(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("ascii")) + 1
            name = Path(path).name
            sink.bytes[name] = sink.bytes.get(name, 0) + size
            self.assertLessEqual(size, line_max)
            self.assertLessEqual(sink.bytes[name], maximum)
            kind = value.get("kind", "history")
            sink.counts[kind] = sink.counts.get(kind, 0) + 1
        def write(path, value, *, maximum=p.BOUNDS["json_bytes"], **kwargs):
            size = len(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("ascii")) + 1
            self.assertLessEqual(size, maximum)
            if Path(path).name == "process-snapshot.json":
                sink.max_snapshot = max(sink.max_snapshot, size)
                sink.latest = value
        self.enterContext(patch.object(p, "_append", new=append))
        self.enterContext(patch.object(p, "_write", new=write))
        self.enterContext(patch.object(self.supervisor, "_output", new=lambda job: self.output))
        return sink

    def test_full_three_hour_query_capacity_is_bounded_and_snapshots_coalesce(self):
        tree = self.monitor()
        self.supervisor.usage(tree.job)
        sink = self.bounded_sinks()
        now = [0.]
        roots = dict(tree.state["records"])
        template = tree.records[15]
        with patch.object(p, "clock", new=lambda: now[0]):
            tree.state.update(last_snapshot=-float("inf"), last_query_summary=-float("inf"))
            for sequence in range(108000):
                now[0] = sequence / 10.
                pid = 100000 + sequence
                query = SimpleNamespace(pid=pid, args=tree.command, poll=lambda: 0)
                record = dict(template, pid=pid, process_start=now[0], rss_bytes=150)
                self.supervisor._query_update(tree.job, tree.state,
                    (query, now[0], time.monotonic() + 2, tree.path), record)
                sampled = roots | {pid: record}
                self.supervisor._snapshot(tree.job, tree.state, sampled, 650)
                self.assertLessEqual(len(tree.state["records"]), 4)
                self.assertLessEqual(len(tree.state["query_recent"]), p.BOUNDS["recent"])
            self.supervisor._query_update(tree.job, tree.state, None, flush=True)
        self.assertEqual(tree.state["query_count"], 108000)
        self.assertLessEqual(sink.counts["snapshot"], 10800)
        self.assertLessEqual(sink.counts.get("membership", 0), 1)
        self.assertLessEqual(sink.counts["query_summary"], 181)
        self.assertLess(sink.max_snapshot, 65536)
        self.assertLess(tree.state["event_count"], p.BOUNDS["events"])
        self.assertTrue(all(size < p.BOUNDS["event_bytes"] for size in sink.bytes.values()))

    def test_thousands_of_finalized_compiler_observations_do_not_expand_snapshots(self):
        tree = self.monitor()
        self.supervisor.usage(tree.job)
        sink = self.bounded_sinks()
        now = [0.]
        root = tree.nodes[12]
        template = dict(tree.records[12], exe=SLEEP, exe_stat=self.pins["tools"]["compiler"]["stat"],
            cmdline=[SLEEP, "0.6"], ppid=12, pgid=12, sid=12, token=self.identity)
        with patch.object(p, "clock", new=lambda: now[0]):
            tree.state["last_snapshot"] = -float("inf")
            for sequence in range(6000):
                now[0] = sequence * 1.8
                pid, birth = 200000 + sequence, 1000. + now[0]
                record = dict(template, pid=pid, process_start=float(pid), creation_time_utc_bounds=[birth, birth + .001],
                    first_observed_clock=now[0], last_observed_clock=now[0], last_observed_time_utc=birth + .25,
                    sample_start_wall=birth + .25, rss_bytes=160)
                event = dict(exe=SLEEP, argv=[SLEEP, "0.6"], wall_time=birth + .2, success=True)
                node = dict(pid=pid, parent=12, thread=False, terminal_verified=True, exited=True,
                    authorized_exec_role="compiler", tool="compiler", phase="compile", execs=[event],
                    birth_wall=birth, exit_wall=birth + .4,
                    exe_sha256_preflight=self.pins["tools"]["compiler"]["sha256"])
                tree.state["records"][pid] = record
                self.supervisor._retire(tree.job, tree.state, {12: root, pid: node})
                self.supervisor._snapshot(tree.job, tree.state, tree.state["records"], 500)
                self.assertEqual(len(tree.state["records"]), 4)
                self.assertLessEqual(len(tree.state["recent_records"]), p.BOUNDS["recent"])
        self.assertEqual(len(tree.state["finished"]), 6000)
        self.assertEqual(sink.counts["history"], 6000)
        self.assertLess(len(json.dumps(tree.state["finished"])), 8 * 1024**2)
        self.assertLess(sink.max_snapshot, 65536)
        self.assertLessEqual(len(sink.latest["records"]), 4 + p.BOUNDS["recent"])
        self.assertGreaterEqual(p.BOUNDS["trace_files"], 6000 + 512)
        self.assertLess(sink.bytes["process-history.jsonl"], p.BOUNDS["history_bytes"])

    def test_previous_live_query_cannot_be_replaced_or_forgotten(self):
        tree = self.monitor()
        query = SimpleNamespace(pid=15, args=tree.command, poll=lambda: None)
        def stalled(timeout):
            raise subprocess.TimeoutExpired(query.args, timeout)
        query.wait = stalled
        self.supervisor._query_update(tree.job, tree.state,
            (query, 15., time.monotonic() + 2, tree.path), tree.records[15])
        with self.assertRaisesRegex(p.Violation, "query still live"):
            self.supervisor._query_update(tree.job, tree.state, None)

    def test_xla_cache_selector_is_supported_and_extra_environment_stays_pinned(self):
        key = "JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES"
        self.assertEqual(p.ENVIRONMENT[key], "xla_gpu_per_fusion_autotune_cache_dir")
        policy = copy.deepcopy(self.pins)
        policy["environment"]["EXTRA_PINNED_SETTING"] = "unchanged"
        p.validate_policy(policy, preflight=False)
        self.supervisor.process_policy = policy
        self.assertEqual(self.supervisor.worker_environment(self.job, {})["EXTRA_PINNED_SETTING"], "unchanged")
        policy["environment"][key] = "xla_gpu_per_fusion_autotune_cache"
        with self.assertRaisesRegex(ValueError, "environment pins"):
            p.validate_policy(policy, preflight=False)

    def test_unlinked_atomic_lease_is_authenticated_but_static_files_remain_strict(self):
        lease = self.output / "completed-sample.json"
        real_open = os.open
        def replace_during_open(path, flags, *args, **kwargs):
            fd = real_open(path, flags, *args, **kwargs)
            if Path(path) == lease and flags & os.O_ACCMODE == os.O_RDONLY and armed[0]:
                armed[0] = False
                p._write(lease, self.lease(sequence=3))
                self.assertEqual(os.fstat(fd).st_nlink, 0)
            return fd
        p._write(lease, self.lease(sequence=1))
        armed = [True]
        with patch.object(p.os, "open", side_effect=replace_during_open):
            self.supervisor.supervision_check(self.job)
        self.assertEqual(self.supervisor._lease_cache[self.identity][1]["sequence"], 1)
        p._write(lease, self.lease(job="0" * 32))
        self.supervisor._lease_cache.clear()
        armed[0] = True
        with patch.object(p.os, "open", side_effect=replace_during_open), self.assertRaisesRegex(p.Violation, "invalid completed"):
            self.supervisor.supervision_check(self.job)
        p._write(lease, self.lease(sequence=1))
        armed[0] = True
        with patch.object(p.os, "open", side_effect=replace_during_open), self.assertRaisesRegex(p.Violation, "aliased"):
            p._json(lease)
        alias = self.output / "lease-hardlink"
        os.link(lease, alias)
        with self.assertRaisesRegex(p.Violation, "aliased"):
            p._lease_json(lease)

    def test_lease_clock_is_captured_after_read_and_throttle_does_not_hide_renewals(self):
        now = [100.]
        def renewed(path):
            now[0] = 100.2
            return self.lease(clock=100.15)
        with patch.object(p, "clock", side_effect=lambda: now[0]), patch.object(p, "_lease_json", side_effect=renewed):
            self.supervisor.supervision_check(self.job)

        self.supervisor._lease_cache.clear()
        reads = []
        def current(path):
            reads.append(now[0])
            return self.lease(sequence=len(reads), clock=now[0])
        now[0] = 200.
        with patch.object(p, "clock", side_effect=lambda: now[0]), patch.object(p, "_lease_json", side_effect=current):
            for _ in range(150):
                self.supervisor.supervision_check(self.job)
                now[0] += .03
        self.assertGreater(len(reads), 50)
        self.supervisor._lease_cache.clear()
        def stalled_read(path):
            now[0] += 3.1
            return self.lease(clock=now[0] - 3.1)
        with patch.object(p, "clock", side_effect=lambda: now[0]), patch.object(p, "_lease_json", side_effect=stalled_read), \
                self.assertRaisesRegex(p.Violation, "Stale"):
            self.supervisor.supervision_check(self.job)

    def test_request_only_lease_checks_the_prepared_guardian_identity(self):
        self.supervisor._known[self.identity] = self.job | dict(watchdog_start=self.job["watchdog_start"] + 1.)
        p._write(self.output / "completed-sample.json", self.lease())
        request = {key: self.job[key] for key in ("id", "output", "config")}
        with self.assertRaisesRegex(p.Violation, "identity mismatch"):
            self.supervisor.supervision_check(request)

    def test_atomic_lease_writer_and_reader_under_concurrent_cpu_load(self):
        path = self.output / "completed-sample.json"
        p._write(path, self.lease())
        def writer():
            for sequence in range(2, 402):
                p._write(path, self.lease(sequence=sequence))
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(writer)
            while not pending.done():
                self.supervisor._lease_cache.clear()
                self.supervisor.supervision_check(self.job)
            pending.result()
        self.supervisor._lease_cache.clear()
        self.supervisor.supervision_check(self.job)
        self.assertEqual(self.supervisor._lease_cache[self.identity][1]["sequence"], 401)

    def test_cached_helper_cannot_replace_failed_fresh_identity_or_rss(self):
        tree = self.monitor(native=True)
        self.compiler_record(tree)
        self.compiler_trace(tree)
        self.supervisor.usage(tree.job)
        self.assertIn(16, tree.state["records"])
        tree.errors.add(16)
        with self.assertRaisesRegex(p.Violation, "fresh live proof"):
            self.supervisor.usage(tree.job)
        self.assertIsNone(tree.state["usage_clock"])
        with self.assertRaisesRegex(p.Violation, "proof missing"):
            self.supervisor.supervision_sample(tree.job)

    def test_processing_delay_cannot_make_old_rss_proof_a_fresh_completed_sample(self):
        tree = self.monitor()
        now = max(record["last_observed_clock"] for record in tree.records.values()) + 3.1
        with patch.object(p, "clock", new=lambda: now), self.assertRaisesRegex(p.Violation, "Stale live process/RSS proof"):
            self.supervisor.usage(tree.job)
        self.assertIsNone(tree.state["usage_clock"])

    def test_completed_native_lifetime_resolves_failed_fresh_helper_read(self):
        tree = self.monitor(native=True)
        record = self.compiler_record(tree)
        tree.state["records"][16] = dict(record)
        tree.errors.add(16)
        self.compiler_trace(tree, ended=True)
        self.assertEqual(self.supervisor.usage(tree.job), 500)
        self.assertIn(16, tree.state["finished"])
        self.assertNotIn(16, tree.state["records"])
        self.assertTrue((self.output / "process-history.jsonl").exists())

    def test_preexec_sample_refreshes_to_approved_live_exec_epoch(self):
        tree = self.monitor(native=True)
        preexec = dict(self.compiler_record(tree, preexec=True))
        self.compiler_trace(tree)
        fresh = dict(preexec, exe=SLEEP, cmdline=[SLEEP, "0.6"],
            exe_stat=self.pins["tools"]["compiler"]["stat"], sample_start_wall=1000.25, last_observed_time_utc=1000.25)
        calls = []
        def sample(pid):
            if pid != 16:
                return copy.deepcopy(tree.records[pid])
            calls.append(pid)
            return dict(preexec if len(calls) == 1 else fresh)
        with patch.object(p, "process_identity", side_effect=sample):
            self.supervisor.usage(tree.job)
        self.assertGreaterEqual(len(calls), 2)
        self.assertEqual(tree.state["records"][16]["exec_epoch"], 1000.2)

    def test_preexec_sample_resolves_only_with_complete_approved_ended_lifetime(self):
        tree = self.monitor(native=True)
        self.compiler_record(tree, preexec=True)
        self.compiler_trace(tree, ended=True)
        self.supervisor.usage(tree.job)
        self.assertEqual(tree.state["finished"][16]["exec_epoch"], "pre_exec_or_cross_exec_sample")
        self.assertNotIn(16, tree.state["records"])

    def test_unknown_proc_image_is_not_waived_by_known_terminal_trace(self):
        tree = self.monitor(native=True)
        record = self.compiler_record(tree, preexec=True)
        record["exe"] = "/unknown/executable"
        self.compiler_trace(tree, ended=True)
        with self.assertRaisesRegex(p.Violation, "Unknown native exec/proc"):
            self.supervisor.usage(tree.job)

    def test_tracer_exit_race_rechecks_and_authenticates_normal_worker_exit(self):
        tree = self.monitor(native=True)
        self.trace('1000.1 exit_group(0) = ?\n', 12)
        tree.state.update(trace=p.NativeTrace(self.output, 12), completed=True)
        tree.state["tracer"].poll = lambda: 0
        tree.application.clear()
        self.supervisor.monitor_context = dict(total_rss_bytes=500)
        with patch.object(p.stage.base, "alive", side_effect=[True, False]):
            self.assertEqual(self.supervisor.usage(tree.job), 500)
        self.assertTrue(tree.state["worker_finished"])
        self.assertIs(self.supervisor.supervision_sample(tree.job), False)

    def test_tracer_exit_does_not_waive_unknown_or_signaled_worker_exit(self):
        tree = self.monitor(native=True)
        self.trace('1000.1 +++ killed by SIGKILL +++\n', 12)
        tree.state.update(trace=p.NativeTrace(self.output, 12), completed=True)
        tree.state["tracer"].poll = lambda: 0
        tree.application.clear()
        self.supervisor.monitor_context = dict(total_rss_bytes=500)
        with patch.object(p.stage.base, "alive", return_value=False), self.assertRaisesRegex(p.Violation, "normal native completion"):
            self.supervisor.usage(tree.job)

    def test_cleanup_rejects_duplicate_snapshot_pid_before_dictionary_conversion(self):
        tree = self.monitor()
        state = tree.state
        state.pop("tracer")
        state.pop("tracer_start")
        p._write(self.output / "trace-permission.json", dict(schema=p.VERSION, job=self.identity,
            **{k: tree.job[k] for k in ("pid", "process_start", "owner_pid", "owner_start", "watchdog_pid", "watchdog_start")}), exclusive=True)
        self.trace('1000.1 exit_group(0) = ?\n', 12)
        record = dict(tree.records[12], classification="worker")
        p._write(self.output / "process-snapshot.json", dict(schema=p.VERSION, job=self.identity,
            watchdog_pid=13, watchdog_start=13., records=[record, dict(record, process_start=99.)]))
        with patch.object(SyntheticBase, "cleanup", return_value=True):
            self.assertFalse(self.supervisor.cleanup(tree.job))
        receipt = p._json(self.output / ("process-cleanup-" + str(os.getpid()) + ".json"))
        self.assertIn("Duplicate", receipt["error"])

    def test_strict_policy_and_serial_environment(self):
        p.validate_policy(self.pins)
        for key, value in (("max_application_processes", 3), ("max_workers", True), ("freshness_s", 4), ("version", "old")):
            bad = copy.deepcopy(self.pins)
            bad[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                p.validate_policy(bad, preflight=False)
        for key in p.ENVIRONMENT:
            bad = copy.deepcopy(self.pins)
            bad["environment"][key] = "wrong"
            with self.subTest(key=key), self.assertRaises(ValueError):
                p.validate_policy(bad, preflight=False)
        env = self.supervisor.worker_environment(self.job, {"XLA_FLAGS": "unsafe", p.TOKEN: self.identity})
        self.assertEqual(env["XLA_FLAGS"], p.ENVIRONMENT["XLA_FLAGS"])
        self.assertEqual(env[p.TOKEN], self.identity)

    def alias_fixture(self):
        target_dir = self.root / "cuda-11.8" / "bin"
        target_dir.mkdir(parents=True)
        target = target_dir / "nvlink"
        p._write(target, dict(inert="metadata only, never executed"), exclusive=True)
        target.chmod(0o700)
        middle, root_alias = self.root / "cuda-current", self.root / "cuda"
        middle.symlink_to("cuda-11.8", target_is_directory=True)
        root_alias.symlink_to("cuda-current", target_is_directory=True)
        alias = root_alias / "bin/nvlink"
        rules = [dict(modes=["synthetic"], phases=["compile", "run"], argv=[str(alias), "--version"])]
        pin = p.tool_pin(target, "runtime", rules, aliases=[alias])
        self.supervisor.process_policy["tools"]["nvlink_version"] = pin
        return SimpleNamespace(target=target, alias=alias, middle=middle, root_alias=root_alias, pin=pin)

    def peak_fixture(self, job=None, value=500):
        job = self.job if job is None else job
        p._write(self.output / "process-rss-peak.json", dict(schema=p.VERSION, job=job["id"], clock=p.clock(),
            peak_sampled_tree_rss_bytes=value, **{k: job[k] for k in ("pid", "process_start", "watchdog_pid", "watchdog_start")}))

    def test_v2_alias_pin_binds_every_link_and_preserves_version_only_argv(self):
        fixture = self.alias_fixture()
        p.validate_policy(self.supervisor.process_policy)
        self.assertEqual(p.VERSION, "strict_process_tree_v2")
        self.assertEqual(fixture.pin["path"], str(fixture.target))
        self.assertEqual(len(fixture.pin["aliases"][0]["links"]), 2)
        self.assertEqual(fixture.pin["aliases"][0]["target"], str(fixture.target))
        argv = [str(fixture.alias), "--version"]
        with patch.object(p, "tool_pin", side_effect=AssertionError("No live bulk hashing")):
            name, pin = self.supervisor._pin(str(fixture.alias), argv, "runtime", self.job, "compile")
            self.assertEqual(name, "nvlink_version")
            self.assertEqual(self.supervisor._pin(str(fixture.target), argv, "runtime", self.job, "run", pin["stat"])[0], name)
        unrelated = self.root / "other-cuda"
        unrelated.symlink_to("cuda-11.8", target_is_directory=True)
        for exe, args in ((str(unrelated / "bin/nvlink"), argv),
                (str(fixture.alias), [str(fixture.alias), "-o", "linked.cubin"]),
                (str(fixture.alias), [str(fixture.alias), "--version", "--extra"])):
            with self.subTest(exe=exe, argv=args), self.assertRaises(p.Violation):
                self.supervisor._pin(exe, args, "runtime", self.job, "compile")
        with self.assertRaises(p.Violation):
            self.supervisor._pin(str(fixture.alias), argv, "runtime", self.job, "encode")

    def test_alias_replacement_to_same_target_and_target_mutation_fail_closed(self):
        fixture = self.alias_fixture()
        argv = [str(fixture.alias), "--version"]
        replacement = self.root / "replacement-link"
        replacement.symlink_to("cuda-11.8", target_is_directory=True)
        os.replace(replacement, fixture.middle)
        self.assertEqual(fixture.alias.resolve(), fixture.target)
        with self.assertRaisesRegex(p.Violation, "alias link metadata changed"):
            self.supervisor._pin(str(fixture.alias), argv, "runtime", self.job, "compile")
        with self.assertRaises(p.Violation):
            p.validate_policy(self.supervisor.process_policy)
        fixture.pin = p.tool_pin(fixture.target, "runtime", fixture.pin["rules"], aliases=[fixture.alias])
        self.supervisor.process_policy["tools"]["nvlink_version"] = fixture.pin
        fixture.target.chmod(0o600)
        with self.assertRaisesRegex(p.Violation, "stat binding changed"):
            self.supervisor._pin(str(fixture.target), argv, "runtime", self.job, "compile")

    def test_alias_redirect_to_another_executable_is_not_a_fallback(self):
        fixture = self.alias_fixture()
        other = self.root / "other-cuda/bin"
        other.mkdir(parents=True)
        target = other / "nvlink"
        target.write_bytes(fixture.target.read_bytes())
        target.chmod(0o700)
        replacement = self.root / "redirect-link"
        replacement.symlink_to("other-cuda", target_is_directory=True)
        os.replace(replacement, fixture.root_alias)
        self.assertEqual(fixture.alias.resolve(), target)
        with self.assertRaisesRegex(p.Violation, "pinned canonical target"):
            self.supervisor._pin(str(fixture.alias), [str(fixture.alias), "--version"], "runtime", self.job, "compile")

    def test_v2_alias_schema_rejects_unknown_alias_fields_and_duplicate_paths(self):
        fixture = self.alias_fixture()
        for mutate in (lambda pin: pin.pop("aliases"),
                lambda pin: pin["aliases"].append(dict(pin["aliases"][0])),
                lambda pin: pin["aliases"][0].update(target="/other/target"),
                lambda pin: pin["aliases"][0].update(regex=".*")):
            policy = copy.deepcopy(self.supervisor.process_policy)
            mutate(policy["tools"]["nvlink_version"])
            with self.assertRaises(ValueError):
                p.validate_policy(policy, preflight=False)
        with self.assertRaises(ValueError):
            p.tool_pin(fixture.target, "runtime", fixture.pin["rules"], aliases=[fixture.alias, fixture.alias])

    def test_v1_authority_rejected_before_account_or_parent_constructor(self):
        rules = copy.deepcopy(self.rules)
        rules["supervision_policy"]["version"] = "strict_process_tree_v1"
        for pin in rules["supervision_policy"]["tools"].values():
            pin.pop("aliases")
        p._write(self.authorization, rules)
        with patch.object(SyntheticBase, "__init__", side_effect=AssertionError("No account inspection")) as parent, \
                patch.object(p.stage.Supervisor, "_account", side_effect=AssertionError("No account API")) as account, \
                patch.object(p.stage.sqlite3, "connect", side_effect=AssertionError("No SQL")) as sql:
            with self.assertRaisesRegex(ValueError, "version"):
                SyntheticSupervisor(self.root, self.authorization)
        parent.assert_not_called()
        account.assert_not_called()
        sql.assert_not_called()

    def test_captured_serial_discovery_shape_uses_inert_prospective_alias_pins(self):
        # Structural reproduction of supplied PIDs/argv, NOT a replay proof of
        # the historical executed inode. All targets and traces are inert tmp data.
        fixture = self.alias_fixture()
        worker = 156003
        job = self.job | dict(pid=worker)
        self.job = job
        self.phases()
        tools = self.supervisor.process_policy["tools"]
        for name, pid, role, argv in (("uname", 156209, "runtime", ["uname", "-p"]),
                ("ptxas", 156214, "compiler", ["{exe}", "--version"])):
            target = self.root / name
            p._write(target, dict(inert=name), exclusive=True)
            target.chmod(0o700)
            argv = [str(target) if arg == "{exe}" else arg for arg in argv]
            tools[name] = p.tool_pin(target, role, [rule(argv, ["compile", "run"])])
        entries = [(156209, str(self.root / "uname"), ["uname", "-p"]),
            (156214, str(self.root / "ptxas"), [str(self.root / "ptxas"), "--version"]),
            (156215, str(fixture.alias), [str(fixture.alias), "--version"])]
        parent = []
        for index, (pid, exe, argv) in enumerate(entries):
            start = 1000.1 + index * .1
            parent.append(f'{start:.6f} vfork() = {pid} <0.000100>\n')
            parent.append(f'{start + .001:.6f} wait4({pid}, [{{WIFEXITED(s) && WEXITSTATUS(s) == 0}}], 0, NULL) = {pid} <0.003000>\n')
            self.trace(f'{start + .0002:.6f} execve({json.dumps(exe)}, {json.dumps(argv)}, 0x0) = 0 <0.000100>\n'
                f'{start + .002:.6f} exit_group(0) = ?\n', pid)
        self.trace("".join(parent), worker)
        state = self.supervisor._state(job)
        state["trace"] = trace = p.NativeTrace(self.output, worker)
        nodes = self.supervisor._native(job, final=True)
        self.assertEqual(set(nodes), {worker, 156209, 156214, 156215})
        for pid, exe, argv in entries:
            self.assertEqual(nodes[pid]["identity_status"], "native_lifetime_verified")
            self.assertEqual(nodes[pid]["exe"], exe)
            self.assertEqual(nodes[pid]["cmdline"], argv)
            self.assertEqual(nodes[pid]["native_identity"]["parent_tgid"], worker)
        node = nodes[156215]
        self.assertEqual(node["classification"], "runtime")
        self.assertEqual(node["canonical_exe"], str(fixture.target))
        self.assertEqual(next(e for e in trace.events if e["pid"] == 156215 and e["kind"] == "exec")["exe"], str(fixture.alias))
        live = dict(exe=str(fixture.target), cmdline=[str(fixture.alias), "--version"],
            exe_stat=fixture.pin["stat"], last_observed_time_utc=1000.305)
        self.assertTrue(self.supervisor._observation_epoch(job, node, live, nodes))
        self.assertEqual(state["native_resource_coverage"]["tool_exec_count"], 3)
        policy = self.supervisor.process_policy
        self.assertEqual((policy["max_workers"], policy["max_application_processes"], policy["runtime_helper_s"], policy["freshness_s"]), (1, 2, 2, 3))

    def test_cleanup_separates_verified_death_from_unapproved_exec_compliance(self):
        self.phases()
        self.trace('1000.1 fork() = 90001 <0.000001>\n'
            '1000.4 wait4(90001, [{WIFEXITED(s) && WEXITSTATUS(s) == 0}], 0, NULL) = 90001 <0.000100>\n'
            '1000.5 +++ exited with 0 +++\n')
        self.trace('1000.2 execve("/unapproved/tool", ["/unapproved/tool", "--version"], 0x0) = 0 <0.000001>\n'
            '1000.3 exit_group(0) = ?\n', 90001)
        state = self.supervisor._state(self.job)
        state.update(trace=p.NativeTrace(self.output, self.job["pid"]), tracer=SimpleNamespace(poll=lambda: 0))
        self.peak_fixture(value=777)
        with patch.object(SyntheticBase, "cleanup", return_value=True):
            self.assertFalse(self.supervisor.cleanup(self.job))
        receipt = p._json(self.output / ("process-cleanup-" + str(os.getpid()) + ".json"))
        self.assertTrue(receipt["termination"]["inherited_verified"])
        self.assertTrue(receipt["termination"]["captured_tree_verified"])
        self.assertFalse(receipt["policy_trace"]["verified"])
        self.assertIn("Unknown native exec", receipt["policy_trace"]["error"])
        self.assertFalse(receipt["residual_unknown"])
        self.assertFalse(receipt["verified"])
        self.assertEqual(receipt["peak_sampled_tree_rss_bytes"], 777)

    def test_missing_capture_does_not_turn_termination_into_verified_cleanup(self):
        with patch.object(SyntheticBase, "cleanup", return_value=True):
            self.assertFalse(self.supervisor.cleanup(self.job))
        receipt = p._json(self.output / ("process-cleanup-" + str(os.getpid()) + ".json"))
        self.assertTrue(receipt["termination"]["inherited_verified"])
        self.assertFalse(receipt["termination"]["captured_tree_verified"])
        self.assertTrue(receipt["residual_unknown"])

    def test_empty_capture_does_not_claim_policy_or_descendant_completeness(self):
        self.phases()
        self.trace("")
        state = self.supervisor._state(self.job)
        state.update(trace=p.NativeTrace(self.output, self.job["pid"]), tracer=SimpleNamespace(poll=lambda: 0))
        self.peak_fixture()
        with patch.object(SyntheticBase, "cleanup", return_value=True):
            self.assertFalse(self.supervisor.cleanup(self.job))
        receipt = p._json(self.output / ("process-cleanup-" + str(os.getpid()) + ".json"))
        self.assertTrue(receipt["termination"]["inherited_verified"])
        self.assertFalse(receipt["policy_trace"]["verified"])
        self.assertIn("incomplete", receipt["policy_trace"]["error"])
        self.assertTrue(receipt["residual_unknown"])

    def test_untraced_child_keeps_residual_unknown_even_after_parent_wait(self):
        self.phases()
        self.trace('1000.1 clone(child_stack=NULL, flags=CLONE_UNTRACED|SIGCHLD) = 90001 <0.000001>\n'
            '1000.4 wait4(90001, [{WIFEXITED(s) && WEXITSTATUS(s) == 0}], 0, NULL) = 90001 <0.000100>\n'
            '1000.5 +++ exited with 0 +++\n')
        self.trace('1000.2 execve("/unapproved/tool", ["/unapproved/tool"], 0x0) = 0 <0.000001>\n', 90001)
        state = self.supervisor._state(self.job)
        state.update(trace=p.NativeTrace(self.output, self.job["pid"]), tracer=SimpleNamespace(poll=lambda: 0))
        self.peak_fixture()
        with patch.object(SyntheticBase, "cleanup", return_value=True):
            self.assertFalse(self.supervisor.cleanup(self.job))
        receipt = p._json(self.output / ("process-cleanup-" + str(os.getpid()) + ".json"))
        self.assertTrue(receipt["termination"]["inherited_verified"])
        self.assertFalse(receipt["termination"]["captured_tree_verified"])
        self.assertTrue(receipt["residual_unknown"])
        self.assertIn("untraced child", receipt["policy_trace"]["causal_error"])

    def test_cumulative_sampled_peak_persists_past_last_sql_or_snapshot_peak(self):
        state = self.supervisor._state(self.job)
        self.supervisor._rss_peak(self.job, state, 100)
        self.supervisor._rss_peak(self.job, state, 900)
        self.supervisor._rss_peak(self.job, state, 200)
        self.assertEqual(p._json(self.output / "process-rss-peak.json")["peak_sampled_tree_rss_bytes"], 900)
        self.phases()
        self.trace('1000.1 +++ exited with 0 +++\n')
        state.update(trace=p.NativeTrace(self.output, self.job["pid"]), tracer=SimpleNamespace(poll=lambda: 0),
            peak_sampled_tree_rss_bytes=100)
        with patch.object(SyntheticBase, "cleanup", return_value=True):
            self.assertTrue(self.supervisor.cleanup(self.job))
        receipt = p._json(self.output / ("process-cleanup-" + str(os.getpid()) + ".json"))
        self.assertEqual(receipt["peak_sampled_tree_rss_bytes"], 900)
        self.assertIsNone(receipt["sampled_rss_error"])

    def test_tool_preflight_hash_and_stat_binding(self):
        bad = copy.deepcopy(self.pins)
        bad["tools"]["compiler"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(p.Violation, "preflight"):
            p.validate_policy(bad)
        for role in ("launcher", "worker", "guardian", "compiler"):
            bad = copy.deepcopy(self.pins)
            bad["tools"][role]["rules"] = []
            with self.assertRaisesRegex(ValueError, "exemptions"):
                p.validate_policy(bad, preflight=False)

    def test_constrained_arguments_and_phase_no_arbitrary_helper(self):
        pin = self.pins["tools"]["compiler"]
        name, _ = self.supervisor._pin(SLEEP, [SLEEP, "0.6"], "compiler", self.job, "compile", pin["stat"])
        self.assertEqual(name, "compiler")
        for exe, argv, phase in ((SLEEP, [SLEEP, "0.7"], "compile"), (SLEEP, [SLEEP, "0.6"], "run"),
                ("/bin/sleep", [SLEEP, "0.6"], "compile"), (PYTHON, [PYTHON, "-c", "pass"], "compiler")):
            with self.subTest(argv=argv), self.assertRaises(p.Violation):
                self.supervisor._pin(exe, argv, "compiler", self.job, phase)
        patterns = [{"integer": [1, 8]}, {"one_of": ["-o"]}, {"output_path_suffix": ".ptx"}]
        self.assertTrue(self.supervisor._argv(patterns, ["2", "-o", str(self.output / "file.ptx")], self.job))
        self.assertFalse(self.supervisor._argv(patterns, ["2", "-o", str(self.root / "file.ptx")], self.job))
        self.assertFalse(self.supervisor._argv(patterns, ["9", "-o", str(self.output / "file.ptx")], self.job))
        self.assertTrue(self.supervisor._argv(['{"mode":"literal","output":"{output}"}'],
            [json.dumps(dict(mode="literal", output=str(self.output)), separators=(",", ":"))], self.job))

    def test_output_path_constraint_accepts_exact_extensionless_compiler_argv(self):
        temporary = self.output / "compiler-tmp"
        temporary.mkdir()
        source, target = temporary / "temp-ptx-A123", temporary / "temp-cubin-B456"
        p._write(source, dict(synthetic="no compiler execution"), exclusive=True)
        pattern = [SLEEP, {"output_path": True}, "-o", {"output_path": True}, "-arch=sm_75", "--warn-on-spills"]
        self.supervisor.process_policy["tools"]["compiler"]["rules"] = [rule(pattern, ["compile"])]
        p.validate_policy(self.supervisor.process_policy, preflight=False)
        argv = [SLEEP, str(source), "-o", str(target), "-arch=sm_75", "--warn-on-spills"]
        self.assertEqual(self.supervisor._pin(SLEEP, argv, "compiler", self.job, "compile")[0], "compiler")
        # Native exec reconciliation may run after either temp file was deleted.
        source.unlink()
        self.assertTrue(self.supervisor._argv(pattern, argv, self.job))
        for wrong in (argv[:-1], argv + ["--extra"], argv[:4] + ["-arch=sm_80", argv[-1]],
                [SLEEP, str(self.root / "external"), *argv[2:]]):
            with self.subTest(argv=wrong), self.assertRaises(p.Violation):
                self.supervisor._pin(SLEEP, wrong, "compiler", self.job, "compile")

    def test_output_path_constraint_rejects_external_noncanonical_and_nonfiles(self):
        temporary = self.output / "compiler-tmp"
        temporary.mkdir()
        directory = temporary / "directory"
        directory.mkdir()
        fifo = temporary / "fifo"
        os.mkfifo(fifo)
        outside = self.root / "outside"
        p._write(outside, {}, exclusive=True)
        linked = temporary / "hardlink"
        os.link(outside, linked)
        for value in ("relative", "/", str(self.output), str(temporary), str(directory), str(fifo), str(linked),
                str(self.output / "elsewhere"), str(self.output / "compiler-tmp-other" / "temp"), str(outside),
                str(temporary) + "/../escape", str(temporary) + "/./temp", str(temporary) + "//temp",
                str(temporary / "temp") + "/", str(temporary / "nul") + "\0"):
            with self.subTest(value=value):
                self.assertFalse(self.supervisor._argv([{"output_path": True}], [value], self.job))

    def test_output_path_constraint_rejects_file_directory_and_dangling_symlinks(self):
        temporary = self.output / "compiler-tmp"
        temporary.mkdir()
        target = temporary / "real"
        p._write(target, {}, exclusive=True)
        file_alias, dangling = temporary / "alias", temporary / "dangling"
        file_alias.symlink_to(target)
        dangling.symlink_to(temporary / "not-created")
        directory_alias = temporary / "directory-alias"
        directory_alias.symlink_to(self.root, target_is_directory=True)
        loop = temporary / "loop"
        loop.symlink_to(loop)
        for value in (file_alias, dangling, directory_alias / "external", loop):
            with self.subTest(path=value):
                self.assertFalse(self.supervisor._argv([{"output_path": True}], [str(value)], self.job))
        for path in (file_alias, dangling, directory_alias, loop, target):
            path.unlink()
        temporary.rmdir()
        temporary.symlink_to(self.root, target_is_directory=True)
        self.assertFalse(self.supervisor._argv([{"output_path": True}], [str(temporary / "external")], self.job))

    def test_frame_select_constraint_accepts_only_exact_bounded_filter(self):
        pattern = [SLEEP, "-vf", {"frame_select": [0, 359]}]
        self.supervisor.process_policy["tools"]["decoder"] = p.tool_pin(SLEEP, "probe", [rule(pattern, ["probe"])])
        p.validate_policy(self.supervisor.process_policy, preflight=False)
        for frame in (0, 1, 9, 10, 99, 100, 359):
            argv = [SLEEP, "-vf", f"select=eq(n\\,{frame})"]
            with self.subTest(frame=frame):
                self.assertEqual(self.supervisor._pin(SLEEP, argv, "probe", self.job, "probe")[0], "decoder")
        for value in ("select=eq(n\\,360)", "select=eq(n\\,999)", "select=eq(n\\,1000)",
                "select=eq(n\\,-1)", "select=eq(n\\,+1)", "select=eq(n\\,01)", "select=eq(n\\,1.0)",
                "select=eq(n,1)", "select=eq(n\\\\,1)", "select=eq(n\\, 1)", "select=eq(n\\,1 )",
                "'select=eq(n\\,1)'", "select=eq(n\\,1)\n", "select=eq(n\\,1),scale=2:2",
                "select=eq(n\\,1);movie=/tmp/other", "select=gte(n\\,1)"):
            with self.subTest(filter=value), self.assertRaises(p.Violation):
                self.supervisor._pin(SLEEP, [SLEEP, "-vf", value], "probe", self.job, "probe")
        for value, expected in (("select=eq(n\\,9)", False), ("select=eq(n\\,10)", True),
                ("select=eq(n\\,20)", True), ("select=eq(n\\,21)", False)):
            self.assertEqual(self.supervisor._argv([{"frame_select": [10, 20]}], [value], self.job), expected)

    def test_new_constraint_schema_is_strict_and_unknown_types_fail_closed(self):
        for constraint in ({"output_path": True}, {"frame_select": [0, 359]}, {"frame_select": [10, 20]}):
            policy = copy.deepcopy(self.pins)
            policy["tools"]["compiler"]["rules"] = [rule([SLEEP, constraint], ["compile"])]
            p.validate_policy(policy, preflight=False)
        invalid = [{"output_path": value} for value in (False, 0, 1, "true", None, [])]
        invalid += [{"frame_select": value} for value in ([0, 360], [-1, 359], [20, 10], [0, True],
            [False, 359], [0., 359], [0], [0, 1, 2], "[0,359]", None)]
        invalid += [{"filter_regex": ".*"}, {"output_path": True, "one_of": ["external"]}]
        for constraint in invalid:
            policy = copy.deepcopy(self.pins)
            policy["tools"]["compiler"]["rules"] = [rule([SLEEP, constraint], ["compile"])]
            with self.subTest(constraint=constraint), self.assertRaisesRegex(ValueError, "constrained tool argument"):
                p.validate_policy(policy, preflight=False)
        self.assertFalse(self.supervisor._argv([{"filter_regex": ".*"}], ["anything"], self.job))

    def lease(self, **changes):
        return dict(schema=p.VERSION, job=self.identity, clock=p.clock(), sequence=1,
            **{key: self.job[key] for key in ("pid", "process_start", "owner_pid", "owner_start", "watchdog_pid", "watchdog_start")}) | changes

    def test_completed_lease_stale_even_when_guardian_alive_no_ledger(self):
        self.supervisor.db = lambda *a, **k: self.fail("Lease path must never use SQL")
        p._write(self.output / "completed-sample.json", self.lease(clock=p.clock() - 3.1))
        with self.assertRaisesRegex(p.Violation, "Stale"):
            self.supervisor.supervision_check(self.job)
        p._write(self.output / "completed-sample.json", self.lease(sequence=2))
        self.supervisor._lease_cache.clear()
        self.supervisor.supervision_check(self.job)
        with patch.object(p, "clock", return_value=p.clock() + 3.2), self.assertRaisesRegex(p.Violation, "Stale"):
            self.supervisor.supervision_check(self.job)

    def test_real_living_stopped_guardian_cannot_renew_lease(self):
        guardian = subprocess.Popen([PYTHON, "-B", "-c", "import time; time.sleep(10)"],
            cwd="/tmp/opencode", start_new_session=True)
        try:
            self.job.update(watchdog_pid=guardian.pid, watchdog_start=p.stage.base.process_start(guardian.pid))
            p._write(self.output / "completed-sample.json", self.lease())
            guardian.send_signal(signal.SIGSTOP)
            self.assertTrue(p.stage.base.alive(guardian.pid, self.job["watchdog_start"]))
            with patch.object(p, "clock", return_value=p.clock() + 3.1), self.assertRaisesRegex(p.Violation, "Stale"):
                self.supervisor.supervision_check(self.job)
        finally:
            guardian.kill()
            guardian.wait(timeout=2)

    def test_startup_grace_missing_replay_and_wrong_identity(self):
        self.supervisor.supervision_check(self.job)
        with patch.object(p, "clock", return_value=p.clock() + 15.1), self.assertRaisesRegex(p.Violation, "missing"):
            self.supervisor.supervision_check(self.job)
        p._write(self.output / "completed-sample.json", self.lease(watchdog_start=1.))
        with self.assertRaisesRegex(p.Violation, "identity"):
            self.supervisor.supervision_check(self.job)
        self.supervisor._lease_cache.clear()
        p._write(self.output / "completed-sample.json", self.lease(sequence=2))
        self.supervisor.supervision_check(self.job)
        p._write(self.output / "completed-sample.json", self.lease(sequence=1))
        with patch.object(p, "clock", return_value=p.clock() + .1), self.assertRaisesRegex(p.Violation, "replay"):
            self.supervisor.supervision_check(self.job)

    def test_sample_requires_completed_usage_and_graphics(self):
        with self.assertRaisesRegex(p.Violation, "proof missing"):
            self.supervisor.supervision_sample(self.job)
        state = self.supervisor._state(self.job)
        state["usage_clock"] = p.clock()
        self.supervisor.supervision_sample(self.job)
        self.assertEqual(p._json(self.output / "completed-sample.json")["sequence"], 1)
        with self.assertRaisesRegex(p.Violation, "proof missing"):
            self.supervisor.supervision_sample(self.job)
        self.supervisor.rules["unit_test_only"] = False
        state["usage_clock"] = p.clock()
        with self.assertRaisesRegex(p.Violation, "total-device"):
            self.supervisor.supervision_sample(self.job)

    def test_pid_reuse_double_read_and_cleanup_members(self):
        real_read = p.read_bounded
        count = 0
        def reused(path, *a, **kw):
            nonlocal count
            data = real_read(path, *a, **kw)
            if Path(path).name == "stat":
                count += 1
                if count == 2:
                    prefix, fields = data.rsplit(b")", 1)
                    words = fields.split()
                    words[19] = str(int(words[19]) + 1).encode()
                    return prefix + b") " + b" ".join(words)
            return data
        with patch.object(p, "read_bounded", side_effect=reused), self.assertRaisesRegex(p.Violation, "PID identity"):
            p.process_identity(os.getpid())
        state = self.supervisor._state(self.job)
        state["records"][12345678] = dict(pid=12345678, process_start=1., classification="compiler")
        with patch.object(SyntheticBase, "members", return_value=[]), patch.object(p.stage.base, "alive", return_value=False), patch("psutil.Process", side_effect=AssertionError("Never adopt reused PID")):
            self.assertEqual(self.supervisor.members(self.job, exhaustive=True), [])

    def test_control_plane_exact_query_and_tracer_arguments_rss_and_exit_race(self):
        # No query is executed. A bounded executable stub supplies a real stat pin
        # for mocked /proc records, including a graphics-query disappearance.
        query_path = self.root / "nvidia-smi"
        p._write(query_path, dict(synthetic="never execute"), exclusive=True)
        query_path.chmod(0o700)
        command = [str(query_path), "--synthetic-exact-query"]
        self.supervisor.process_policy["tools"]["query"] = p.tool_pin(query_path, "query", [rule(command)])
        job = self.job | dict(owner_pid=11, owner_start=11., pid=12, process_start=12., watchdog_pid=13, watchdog_start=13.)
        template = p.process_identity(os.getpid())
        commands = {11: self.pins["tools"]["launcher"]["rules"][0]["argv"],
            12: [PYTHON, "-B", SCRIPT, "--worker", str(self.authorization)],
            13: [PYTHON, "-B", SCRIPT, "--guardian", str(self.authorization)],
            14: ["/usr/bin/strace", "--synthetic-exact-trace"], 15: command}
        records = {}
        for pid, role in ((11, "launcher"), (12, "worker"), (13, "guardian"), (14, "tracer"), (15, "query")):
            pin = self.supervisor.process_policy["tools"][role]
            records[pid] = copy.deepcopy(template) | dict(pid=pid, process_start=float(pid), ppid=11 if pid in (12, 13) else 13,
                pgid=12 if pid == 12 else 13, sid=12 if pid == 12 else 13,
                token=self.identity if pid == 12 else None, exe=pin["path"], exe_stat=pin["stat"],
                cmdline=commands[pid], rss_bytes=pid * 10)
        processes = {pid: SimpleNamespace(pid=pid) for pid in records}
        processes[11].children = lambda recursive=False: [processes[n] for n in (12, 13, 14, 15)]
        processes[13].children = lambda recursive=False: [processes[n] for n in (14, 15)]
        state = self.supervisor._state(job)
        state.update(tracer=SimpleNamespace(pid=14, args=commands[14], poll=lambda: None), tracer_start=14.)
        p._write(self.output / "process-trace-stderr", {})
        query = MagicMock(pid=15, args=command)
        query.poll.return_value = None
        self.supervisor._monitor_query = (query, 15., time.monotonic() + 2, query_path)
        def identity(pid):
            return copy.deepcopy(records[pid])
        with patch("psutil.Process", side_effect=lambda pid: processes[pid]), \
                patch.object(self.supervisor, "members", return_value=[processes[12]]), \
                patch.object(self.supervisor, "_native", return_value={12: dict(thread=False, exited=False)}), \
                patch.object(self.supervisor, "_phases", return_value=[dict(name="compile")]), \
                patch.object(p, "process_identity", side_effect=identity):
            self.assertEqual(self.supervisor.usage(job), 650)
            self.assertEqual(self.supervisor.monitor_context["total_rss_bytes"], 650)
            processes[11].children = lambda recursive=False: [processes[n] for n in (13, 14, 15)]
            with patch.object(self.supervisor, "members", return_value=[]):
                self.assertEqual(self.supervisor.usage(job), 650)
                self.assertIn(12, self.supervisor.monitor_context["application_pids"])
            root_reads = []
            def transient_root(pid):
                if pid == 12:
                    root_reads.append(pid)
                    if len(root_reads) == 1:
                        raise PermissionError("transient vfork proc fields")
                return identity(pid)
            with patch.object(p, "process_identity", side_effect=transient_root), \
                    patch.object(p.stage.base, "alive", return_value=True):
                self.assertEqual(self.supervisor.usage(job), 650)
                self.assertEqual(len(root_reads), 2)
            def unreadable_root(pid):
                if pid == 12:
                    raise PermissionError("persistent live identity failure")
                return identity(pid)
            with patch.object(p, "process_identity", side_effect=unreadable_root), \
                    patch.object(p.stage.base, "alive", return_value=True), \
                    self.assertRaisesRegex(p.Violation, "Missing exact live worker identity"):
                self.supervisor.usage(job)
            self.supervisor.rules["aggregate_cpu_tree_rss_bytes"] = 649
            with self.assertRaisesRegex(p.Violation, "includes tracer/query"):
                self.supervisor.usage(job)
            self.supervisor.rules["aggregate_cpu_tree_rss_bytes"] = 1024**3
            records[14]["cmdline"] = ["/usr/bin/strace", "--wrong"]
            with self.assertRaisesRegex(p.Violation, "Unknown tracer"):
                self.supervisor.usage(job)
            records[14]["cmdline"] = commands[14]
            records[15]["cmdline"] = [str(query_path), "--wrong"]
            with self.assertRaisesRegex(p.Violation, "query identity/argv"):
                self.supervisor.usage(job)
            records[15]["cmdline"] = command
            def vanished(pid):
                if pid == 15:
                    raise FileNotFoundError("owned query completed")
                return identity(pid)
            def completed(timeout):
                query.poll.return_value = 0
                return 0
            query.wait.side_effect = completed
            with patch.object(p, "process_identity", side_effect=vanished):
                self.assertEqual(self.supervisor.usage(job), 500)
                query.wait.assert_called_once()
            self.supervisor._monitor_query = None
            with self.assertRaisesRegex(p.Violation, "Unknown helper"):
                self.supervisor.usage(job)

    def test_bounded_nofollow_reads_events_and_job_scope(self):
        target = self.root / "sentinel"
        p._write(target, dict(old="unchanged"), exclusive=True)
        before = p.read_bounded(target, 1024)
        alias = self.output / "alias"
        alias.symlink_to(target)
        for operation in (lambda: p.read_bounded(alias, 1024), lambda: p._write(alias, {}), lambda: p._append(alias, {}, 1024)):
            with self.assertRaises(OSError):
                operation()
        self.assertEqual(p.read_bounded(target, 1024), before)
        alias.unlink()
        os.link(target, alias)
        with self.assertRaisesRegex(p.Violation, "aliased"):
            p._append(alias, {}, 1024)
        alias.unlink()
        self.assertEqual(p.read_bounded(target, 1024), before)
        with self.assertRaisesRegex(p.Violation, "overflow"):
            p.read_bounded(target, 1)
        with self.assertRaisesRegex(p.Violation, "overflow"):
            p._append(self.output / "events", dict(x="x" * 40), 16)
        with self.assertRaisesRegex(p.Violation, "job-scoped"):
            self.supervisor._output(self.job | dict(output=str(self.root)))

    def test_trace_parser_unfinished_threads_exec_and_short_lived_evidence(self):
        trace = p.NativeTrace(self.output, 10)
        self.trace('1000.100000 clone(child_stack=NULL, flags=CLONE_VM|CLONE_THREAD) = 11 <0.000010>\n', 10)
        self.trace('1000.200000 execve("/usr/bin/true", ["/usr/bin/true"], 0x0 /* 0 vars */) = 0 <0.000001>\n1000.201000 +++ exited with 0 +++\n', 11)
        events = trace.drain(final=True)
        self.assertEqual([e["kind"] for e in events], ["birth", "exec", "exit"])
        self.assertTrue(events[0]["thread"])
        self.assertEqual(events[1]["exe"], "/usr/bin/true")
        self.assertIsNone(trace._parse(20, '1000.3 vfork( <unfinished ...>'))
        resumed = trace._parse(20, '1000.4 <... vfork resumed>) = 21 <0.100000>')
        self.assertEqual(resumed["child"], 21)
        self.assertEqual(resumed["birth_end_wall"], 1000.4)
        with self.assertRaisesRegex(p.Violation, "Truncated"):
            trace._parse(11, '1000.5 execve("/usr/bin/true", ["/usr/bin/true", ...], 0x0) = 0 <0.0>')

    def test_wait4_rusage_only_records_fields_actually_traced(self):
        trace = p.NativeTrace(self.output, 10)
        prefix = '1000.4 wait4(-1, [{WIFEXITED(s) && WEXITSTATUS(s) == 0}], 0, '
        usage = trace._parse(10, prefix + '{ru_utime={tv_sec=0, tv_usec=1234}, ru_stime={tv_sec=0, tv_usec=567}, ru_maxrss=42, ...}) = 11 <0.000100>')
        self.assertEqual(usage["child"], 11)
        self.assertEqual(usage["rusage"]["cpu_user_s"], .001234)
        self.assertEqual(usage["rusage"]["cpu_system_s"], .000567)
        self.assertEqual(usage["rusage"]["max_rss_bytes"], 42 * 1024)
        absent = trace._parse(10, prefix + 'NULL) = 11 <0.000100>')
        self.assertEqual(absent["rusage"]["status"], "unavailable")
        self.assertIsNone(absent["rusage"]["cpu_user_s"])
        abbreviated = trace._parse(10, prefix + '{ru_utime={tv_sec=0, tv_usec=1234}, ...}) = 11 <0.000100>')
        self.assertEqual(abbreviated["rusage"]["status"], "partial")
        self.assertIsNone(abbreviated["rusage"]["max_rss_bytes"])

    def test_trace_read_line_file_count_replacement_and_partial_bounds(self):
        path = self.trace("1.0 +++ exited with 0 +++\n", 10)
        trace = p.NativeTrace(self.output, 10)
        with patch.dict(p.BOUNDS, read_bytes=1), self.assertRaisesRegex(p.Violation, "overflow"):
            trace.drain()
        with patch.dict(p.BOUNDS, line_bytes=2), self.assertRaisesRegex(p.Violation, "line overflow"):
            trace.drain()
        trace.drain()
        replacement = self.trace("2.0 +++ exited with 0 +++\n", 12)
        os.replace(replacement, path)
        with self.assertRaisesRegex(p.Violation, "replaced"):
            trace.drain()
        self.trace("2.0 exit_group(0) = ?", 11)
        with self.assertRaisesRegex(p.Violation, "Incomplete"):
            p.NativeTrace(self.output, 10).drain(final=True)
        with patch.dict(p.BOUNDS, trace_files=1), self.assertRaisesRegex(p.Violation, "file overflow"):
            p.NativeTrace(self.output, 10).drain()

    def test_native_unknown_helper_under_cap_retains_unverified_evidence(self):
        self.phases()
        pid = self.job["pid"]
        self.trace('1000.1 fork() = 90001 <0.000001>\n', pid)
        self.trace('1000.2 execve("/usr/bin/true", ["/usr/bin/true"], 0x0) = 0 <0.000001>\n1000.3 +++ exited with 0 +++\n', 90001)
        state = self.supervisor._state(self.job)
        state["trace"] = p.NativeTrace(self.output, pid)
        with self.assertRaisesRegex(p.Violation, "Unknown native exec"):
            self.supervisor._native(self.job)
        self.assertEqual(state["nodes"][90001]["identity_status"], "native_only_unverified")
        self.assertEqual(state["nodes"][90001]["classification"], "unidentified")
        self.assertTrue(any('"exe":"/usr/bin/true"' in line for path in self.output.glob("process-events-*.jsonl") for line in path.read_text().splitlines()))

    def test_native_birth_cannot_bind_reused_pid_to_known_compiler(self):
        self.phases()
        self.trace('1000.1 fork() = 90001 <0.000001>\n')
        self.trace('1000.2 execve("/usr/bin/sleep", ["/usr/bin/sleep", "0.6"], 0x0) = 0 <0.000001>\n', 90001)
        state = self.supervisor._state(self.job)
        state["trace"] = p.NativeTrace(self.output, self.job["pid"])
        state["records"][90001] = p.process_identity(os.getpid()) | dict(pid=90001,
            exe=SLEEP, cmdline=[SLEEP, "0.6"], creation_time_utc_bounds=[2000., 2000.01])
        with self.assertRaisesRegex(p.Violation, "PID reuse"):
            self.supervisor._native(self.job)
        self.assertEqual(state["nodes"][90001]["classification"], "unidentified")

    def test_native_lifetime_needs_complete_approved_lineage_and_never_adopts_pid(self):
        self.phases()
        self.trace('1000.1 fork() = 90001 <0.000001>\n')
        self.trace('1000.2 execve("/usr/bin/sleep", ["/usr/bin/sleep", "--version"], 0x0) = 0 <0.000001>\n'
            '1000.3 exit_group(0) = ?\n1000.4 +++ exited with 0 +++\n', 90001)
        state = self.supervisor._state(self.job)
        state["trace"] = p.NativeTrace(self.output, self.job["pid"])
        node = self.supervisor._native(self.job)[90001]
        self.assertEqual(node["identity_status"], "native_lifetime_verified")
        self.assertIsNone(node["process_start"])
        self.assertEqual(node["native_identity"]["worker_start"], self.job["process_start"])
        self.assertEqual(node["native_identity"]["exit_wall_bounds"], [1000.3, 1000.4])
        self.assertFalse(node["cleanup_eligible"])
        self.assertEqual(node["resource_observation"]["rss_status"], "not_sampled")
        self.assertIsNone(node["resource_observation"]["rss_bytes"])
        self.assertEqual(node["resource_observation"]["cpu_status"], "unavailable")
        self.assertNotIn(90001, state["records"])
        with patch.object(SyntheticBase, "members", return_value=[]), patch("psutil.Process", side_effect=AssertionError("Never signal native-only PIDs")):
            self.assertEqual(self.supervisor.members(self.job, exhaustive=True), [])
        # An unrelated new proc identity at that PID must not inherit this proof.
        state["records"][90001] = p.process_identity(os.getpid()) | dict(pid=90001,
            exe=SLEEP, cmdline=[SLEEP, "--version"], creation_time_utc_bounds=[2000., 2000.01])
        with self.assertRaisesRegex(p.Violation, "PID reuse"):
            self.supervisor._native(self.job)

    def test_short_native_helpers_still_enforce_overlap_cap(self):
        self.phases()
        self.trace('1000.1 fork() = 90001 <0.000001>\n1000.2 fork() = 90002 <0.000001>\n')
        for pid in (90001, 90002):
            self.trace('1000.25 execve("/usr/bin/sleep", ["/usr/bin/sleep", "--version"], 0x0) = 0 <0.000001>\n'
                '1000.3 +++ exited with 0 +++\n', pid)
        state = self.supervisor._state(self.job)
        state["trace"] = p.NativeTrace(self.output, self.job["pid"])
        with self.assertRaisesRegex(p.Violation, "overlapping helpers"):
            self.supervisor._native(self.job)

    def test_native_only_pid_reuse_still_fails_after_verified_exit(self):
        self.phases()
        self.trace('1000.1 fork() = 90001 <0.000001>\n1000.5 fork() = 90001 <0.000001>\n')
        self.trace('1000.2 execve("/usr/bin/sleep", ["/usr/bin/sleep", "--version"], 0x0) = 0 <0.000001>\n'
            '1000.3 +++ exited with 0 +++\n', 90001)
        state = self.supervisor._state(self.job)
        state["trace"] = p.NativeTrace(self.output, self.job["pid"])
        with self.assertRaisesRegex(p.Violation, "Native PID reuse"):
            self.supervisor._native(self.job)

    def test_native_terminal_syscall_without_exit_confirmation_is_not_a_lifetime(self):
        self.phases()
        self.trace('1000.1 fork() = 90001 <0.000001>\n')
        self.trace('1000.2 execve("/usr/bin/sleep", ["/usr/bin/sleep", "--version"], 0x0) = 0 <0.000001>\n'
            '1000.3 exit_group(0) = ?\n', 90001)
        state = self.supervisor._state(self.job)
        state["trace"] = p.NativeTrace(self.output, self.job["pid"])
        node = self.supervisor._native(self.job)[90001]
        self.assertEqual(node["identity_status"], "native_only_unverified")
        state["tracer"] = SimpleNamespace(poll=lambda: 0)
        with patch.object(SyntheticBase, "cleanup", return_value=True):
            self.assertFalse(self.supervisor.cleanup(self.job))

    def test_native_unknown_wait4_child_cannot_supply_exit_or_resources(self):
        self.phases()
        self.trace('1000.1 fork() = 90001 <0.000001>\n'
            '1000.3 wait4(-1, [{WIFEXITED(s) && WEXITSTATUS(s) == 0}], 0, NULL) = 90002 <0.000010>\n')
        self.trace('1000.2 execve("/usr/bin/sleep", ["/usr/bin/sleep", "--version"], 0x0) = 0 <0.000001>\n', 90001)
        state = self.supervisor._state(self.job)
        state["trace"] = p.NativeTrace(self.output, self.job["pid"])
        with self.assertRaisesRegex(p.Violation, "native wait4 child identity"):
            self.supervisor._native(self.job)

    def test_failed_pinned_exec_does_not_establish_a_native_tool_lifetime(self):
        self.phases()
        self.trace('1000.1 fork() = 90001 <0.000001>\n')
        self.trace('1000.2 execve("/usr/bin/sleep", ["/usr/bin/sleep", "--version"], 0x0) = -1 ENOENT <0.000001>\n'
            '1000.3 +++ exited with 1 +++\n', 90001)
        state = self.supervisor._state(self.job)
        state["trace"] = p.NativeTrace(self.output, self.job["pid"])
        self.assertEqual(self.supervisor._native(self.job)[90001]["identity_status"], "native_only_unverified")
        state["tracer"] = SimpleNamespace(poll=lambda: 0)
        with patch.object(SyntheticBase, "cleanup", return_value=True):
            self.assertFalse(self.supervisor.cleanup(self.job))

    def test_phase_capacity_is_prospective_and_supports_2048_events(self):
        self.assertEqual(self.pins["bounds"]["phase_events"], 2048)
        bad = copy.deepcopy(self.pins)
        bad["bounds"]["phase_events"] = 256
        with self.assertRaisesRegex(ValueError, "frozen"):
            p.validate_policy(bad, preflight=False)
        event = dict(job=self.identity, pid=self.job["pid"], process_start=self.job["process_start"],
            name="compile", clock=p.clock(), wall_time=time.time())
        for sequence in range(1, 2047):
            p._append(self.output / "phase-events.jsonl", event | dict(sequence=sequence), p.BOUNDS["phase_bytes"])
        self.supervisor._state(self.job)["phase_sequence"] = 2046
        for name in ("compile", "run"):
            self.supervisor.phase(self.job, name)
        self.assertEqual(p._json(self.output / "current-phase.json")["sequence"], 2048)
        self.assertEqual(len(self.supervisor._phases(self.job)), 2048)
        with self.assertRaisesRegex(p.Violation, "Phase telemetry overflow"):
            self.supervisor.phase(self.job, "compile")

    def test_cleanup_stops_before_telemetry_or_hashing(self):
        events = []
        with patch.object(SyntheticBase, "cleanup", side_effect=lambda job: events.append("stop") or True), \
                patch.object(self.supervisor, "_state", side_effect=lambda job: events.append("telemetry") or dict(records={})), \
                patch.object(p, "tool_pin", side_effect=AssertionError("No cleanup preflight")):
            self.assertFalse(self.supervisor.cleanup(self.job))
        self.assertEqual(events[0], "stop")
        final = p._json(self.output / ("process-cleanup-" + str(os.getpid()) + ".json"))
        self.assertFalse(final["verified"])
        self.assertTrue(final["termination"]["inherited_verified"])
        self.assertTrue(final["residual_unknown"])

    def test_ptrace_denial_never_publishes_readiness(self):
        proof = self.lease()
        proof.update(owner_pid=self.job["owner_pid"], owner_start=self.job["owner_start"])
        p._write(self.output / "trace-permission.json", proof, exclusive=True)
        p._write(self.output / "current-phase.json", dict(name="startup"), exclusive=True)
        denied = SimpleNamespace(pid=99999999, poll=lambda: 1)
        with patch.dict(os.environ, self.supervisor.process_policy["environment"]), \
                patch.object(p.subprocess, "Popen", return_value=denied), \
                patch.object(p.stage.base, "process_start", side_effect=lambda pid: self.job["watchdog_start"] if pid == os.getpid() else 1.):
            with self.assertRaisesRegex(p.Violation, "ptrace attachment unavailable.*fail closed"):
                self.supervisor._attach(self.job)
        self.assertFalse((self.output / "completed-sample.json").exists())

    def run_tree(self, case):
        rules = self.rules | dict(case=case)
        p._write(self.authorization, rules)
        supervisor = SyntheticSupervisor(self.root, self.authorization)
        job = self.job.copy()
        job.pop("watchdog_pid")
        job.pop("watchdog_start")
        job.pop("pid")
        job.pop("process_start")
        p._write(self.output / "live.json", job)
        log_fd = os.open(self.output / "synthetic.log", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        worker = guardian = None
        try:
            env = supervisor.worker_environment(job, dict(os.environ, MACRO2_ACTIVE_JOB_TOKEN=self.identity))
            worker = subprocess.Popen([PYTHON, "-B", SCRIPT, "--worker", str(self.authorization)],
                cwd="/tmp/opencode", env=env, stdout=log_fd, stderr=log_fd, start_new_session=True)
            job.update(pid=worker.pid, process_start=p.stage.base.process_start(worker.pid), started_clock=p.clock())
            p._write(self.output / "live.json", job)
            env.pop(p.TOKEN)
            guardian = subprocess.Popen([PYTHON, "-B", SCRIPT, "--guardian", str(self.authorization)],
                cwd="/tmp/opencode", env=env, stdout=log_fd, stderr=log_fd, start_new_session=True)
            job.update(watchdog_pid=guardian.pid, watchdog_start=p.stage.base.process_start(guardian.pid))
            p._write(self.output / "live.json", job)
            until = time.monotonic() + 10
            while worker.poll() is None and time.monotonic() < until:
                if guardian.poll() is not None:
                    break
                supervisor.supervision_check(job)
                time.sleep(.02)
            if worker.poll() is None:
                supervisor.cleanup(job)
            worker.wait(timeout=2)
            guardian.wait(timeout=2)
            supervisor.cleanup(job)
        finally:
            for child in (worker, guardian):
                if child is not None and child.poll() is None:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait(timeout=2)
            os.close(log_fd)
        stop = p._json(self.output / "stop.json")["error"] if (self.output / "stop.json").exists() else None
        log = p.read_bounded(self.output / "synthetic.log", 65536).decode("ascii", "replace")
        if stop and "ptrace attachment unavailable" in stop:
            self.fail("Native ptrace unavailable; implementation failed closed: " + stop + log)
        self.assertFalse(supervisor.members(job, exhaustive=True))
        return job, stop, log

    def test_actual_ptrace_handshake_serial_helper_total_rss_and_cleanup(self):
        job, stop, log = self.run_tree("known")
        evidence = [p._json(path) for path in self.output.glob("process-cleanup-*.json")]
        self.assertIsNone(stop, str(stop) + log + repr(evidence))
        self.assertTrue((self.output / "done.json").exists(), log)
        proof = p._json(self.output / "trace-permission.json")
        self.assertEqual(proof["watchdog_pid"], job["watchdog_pid"])
        events = [json.loads(line) for path in self.output.glob("process-events-*.jsonl") for line in path.read_text().splitlines()]
        snapshots = [e for e in events if e["kind"] == "snapshot"]
        self.assertTrue(any(any(r.get("classification") == "compiler" for r in e["records"]) for e in snapshots), log)
        for snapshot in snapshots:
            self.assertEqual(snapshot["last_sampled_rss_bytes"], sum(r["rss_bytes"] for r in snapshot["records"]))
            self.assertGreaterEqual(snapshot["total_rss_bytes"], snapshot["last_sampled_rss_bytes"])
            tracer = next(r for r in snapshot["records"] if r.get("classification") == "tracer")
            self.assertGreater(tracer["rss_bytes"], 0)
            self.assertEqual(tracer["pgid"], job["watchdog_pid"])
            self.assertIsNone(tracer["token"])
        self.assertTrue(any(e["kind"] == "native" and e["evidence"]["kind"] == "exec" for e in events))
        self.assertLess(len(snapshots), 12, "Snapshots must coalesce, not emit every poll")
        self.assertTrue(list(self.output.glob("process-cleanup-*.json")))
        self.assertTrue(all(e["verified"] for e in evidence), repr(evidence))
        final_records = [r for e in evidence for r in e["records"] if r.get("classification") == "compiler"]
        self.assertTrue(final_records)
        self.assertTrue(all("exit_clock_bounds" in r for r in final_records))

    def test_actual_native_short_lived_unknown_helper_below_cap(self):
        _, stop, log = self.run_tree("unknown_short")
        self.assertIsNotNone(stop, log)
        self.assertIn("Unknown native exec", stop, log)
        events = [json.loads(line) for path in self.output.glob("process-events-*.jsonl") for line in path.read_text().splitlines()]
        self.assertTrue(any(e["kind"] == "native" and e["evidence"].get("exe") == "/usr/bin/true" for e in events), log)

    def short_helper(self, case):
        _, stop, log = self.run_tree(case)
        evidence = [p._json(path) for path in self.output.glob("process-cleanup-*.json")]
        self.assertIsNone(stop, str(stop) + log + repr(evidence))
        self.assertTrue((self.output / "done.json").exists(), log)
        finals = [p._json(path) for path in self.output.glob("process-cleanup-*.json")]
        self.assertTrue(all(value["verified"] for value in finals), repr(finals))
        nodes = [node for value in finals for node in value["native_nodes"] if node.get("classification") == "compiler"]
        self.assertTrue(nodes, repr(finals))
        for node in nodes:
            self.assertEqual(node["identity_status"], "native_lifetime_verified")
            self.assertEqual(node["cmdline"], [SLEEP, "--version"])
            self.assertEqual(node["native_identity"]["exit_evidence"], "native_wait4_reaped")
            self.assertIsNone(node["process_start"])
            self.assertEqual(node["resource_observation"]["rss_status"], "not_sampled")
            self.assertIsNone(node["resource_observation"]["rss_bytes"])
            self.assertGreater(node["resource_observation"]["elapsed_wall_s_bounds"][1], 0)
            self.assertFalse(node["cleanup_eligible"])
            self.assertFalse(any(record["pid"] == node["pid"] for value in finals for record in value["records"]))
        coverage = finals[-1]["native_resource_coverage"]
        self.assertEqual(coverage["tool_exec_count"], 1)
        self.assertIn(nodes[0]["pid"], coverage["descendant_pids"])
        self.assertIn(nodes[0]["pid"], coverage["native_only_exited_pids"])
        return nodes

    def test_actual_known_short_version_helper_succeeds_without_proc_sample(self):
        nodes = self.short_helper("known_short")
        self.assertTrue(all(node["resource_observation"]["cpu_status"] == "unavailable" for node in nodes))

    def test_actual_known_short_helper_native_wait4_resources_when_reported(self):
        nodes = self.short_helper("short_rusage")
        for node in nodes:
            usage = node["resource_observation"]
            self.assertEqual(usage["cpu_status"], "available")
            self.assertGreaterEqual(usage["cpu_user_s"], 0)
            self.assertGreaterEqual(usage["cpu_system_s"], 0)

    def test_actual_serial_short_helpers_during_live_monitoring(self):
        _, stop, log = self.run_tree("serial_short")
        self.assertIsNone(stop, str(stop) + log)
        finals = [p._json(path) for path in self.output.glob("process-cleanup-*.json")]
        self.assertTrue(all(value["verified"] for value in finals), repr(finals))
        self.assertTrue(all(value["native_resource_coverage"]["tool_exec_count"] == 10 for value in finals))

    def test_actual_overlapping_helpers_exceed_two(self):
        _, stop, log = self.run_tree("overlap")
        self.assertIsNotNone(stop, log)
        self.assertRegex(stop, "overlapping helpers|Application process cap")

    def test_actual_args_mismatch_fails_and_cleans_child(self):
        _, stop, log = self.run_tree("wrong_args")
        self.assertIsNotNone(stop, log)
        self.assertIn("args mismatch", stop)

    def test_actual_unknown_interpreter_helper_below_cap(self):
        _, stop, log = self.run_tree("unknown_live")
        self.assertIsNotNone(stop, log)
        self.assertRegex(stop, "Unknown native exec|Unknown helper identity")

    def test_no_backend_imports(self):
        self.assertFalse({"mujoco", "jax", "torch", "warp"} & set(sys.modules))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] in ("--worker", "--guardian"):
        child_entry(sys.argv[1], sys.argv[2])
    else:
        unittest.main()
