"""Prospective, Linux-only process proof for a new authority, never old accounts.

Use ``class Supervisor(ProcessSupervisionMixin, contact.Supervisor)``. Stage1
must call worker_environment before Popen, prepare_worker before WorkerBudget,
supervision_check in both independent check loops, and supervision_sample only
AFTER successful usage/graphics and BEFORE publishing SQL readiness. Backend
imports must remain behind WorkerBudget. The lease path never opens a ledger.
supervision_sample returns False on a verified normal worker-exit race; the
watch loop should return without publishing SQL readiness in that case.
If the new authority constructor bypasses historical parent constructors, call
initialize_process_supervision(rules) before its first account inspection.

Authority schema: supervision_policy = supervision_policy(tools). Each named
tool is tool_pin(path, role, rules), where a rule has modes, phases, and argv.
argv is an exact, fixed-length list. Strings expand only the documented job
placeholders; constrained arguments may be {one_of: [strings]},
{output_path_suffix: '.ptx'}, {integer: [minimum, maximum]}, {output_path: True}
(extensionless compiler files strictly under output/compiler-tmp), or
{frame_select: [0, 359]} (exact select=eq(n\\,INDEX) syntax). There are no
basename, PATH, arbitrary regex, or interpreter/helper exemptions. Pin every
launcher/worker/guardian interpreter separately if their executables differ.
tool_pin(..., aliases=[absolute_path]) explicitly binds an invocation alias,
every traversed symlink's lstat/readlink metadata, and the canonical tool pin.
These are prospective bindings, never proof of a historical executed inode.
Placeholders are {output}, {request}, {job}, {directory}, {authorization},
{pid}, {guardian_pid}, and {owned} (the exact inherited watcher --owned JSON).
Other braces/text are literal, so pinned JSON arguments need no escaping.
The tracer has no rules: its complete command is constructed here. A query pin
is optional for CPU-only tests, mandatory whenever graphics launches a query.

strace is causal evidence, not a sandbox. Detection is bounded by monitor
sampling, and overflow stops execution rather than dropping events. An exited
helper may have a native lifetime identity anchored to the verified worker,
complete fork/approved exec/exit evidence, and unchanged preflight tool pins.
This never supplies a /proc start tick or a live cleanup target. Unsampled RSS
and CPU remain unknown unless native wait4 reports resource usage. No GPU
dependency is imported: per-PID GPU memory is explicitly unavailable; inherited
graphics must still enforce total-device memory/free capacity/temperature.
"""
import ast
from collections import deque
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import time

from scripts import stage1_campaign as stage

Violation = stage.HardViolation
VERSION = "strict_process_tree_v2"
TOKEN = "MACRO2_ACTIVE_JOB_TOKEN"
ENVIRONMENT = {
    "XLA_FLAGS": "--xla_gpu_force_compilation_parallelism=1 --xla_gpu_enable_llvm_module_compilation_parallelism=false",
    "JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES": "xla_gpu_per_fusion_autotune_cache_dir",
    "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1",
}
BOUNDS = dict(trace_bytes=32 * 1024**2, trace_files=16384, trace_lines=131072,
    line_bytes=65536, read_bytes=1024**2, event_bytes=128 * 1024**2,
    events=131072, identities=16384, json_bytes=1024**2, phase_bytes=1024**2,
    phase_events=2048, proc_bytes=65536, recent=8, active_records=64,
    history_bytes=32 * 1024**2, query_summary_s=60)
PHASES = ["startup", "compile", "run", "encode", "probe", "cleanup"]
ROLES = {"launcher", "worker", "guardian", "tracer", "query", "compiler", "encoder", "probe", "runtime"}
SERIAL = {"compiler", "encoder", "probe", "runtime"}


def clock():
    return time.clock_gettime(time.CLOCK_BOOTTIME)


def _stat(info):
    return dict(dev=info.st_dev, ino=info.st_ino, size=info.st_size,
        mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns, mode=info.st_mode)


def _regular(fd, maximum):
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > maximum:
        raise Violation("Nonregular/aliased/overflowed process telemetry")
    return info


def read_bounded(path, maximum, *, proc=False):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        if not proc:
            _regular(fd, maximum)
        data = bytearray()
        while len(data) <= maximum:
            block = os.read(fd, min(65536, maximum + 1 - len(data)))
            if not block:
                return bytes(data)
            data.extend(block)
        raise Violation("Process telemetry read overflow")
    finally:
        os.close(fd)


def _json(path, maximum=BOUNDS["json_bytes"]):
    return json.loads(read_bounded(path, maximum))


def _lease_json(path):
    """Only an atomically replaced lease may be read through an unlinked old fd.

    The caller still authenticates every identity, sequence and clock. Static
    authority, native trace and other telemetry readers retain nlink == 1.
    """
    if Path(path).name != "completed-sample.json":
        raise Violation("Unlinked reads are restricted to completed monitor leases")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink not in (0, 1) or before.st_size > 4096:
            raise Violation("Nonregular/aliased/overflowed completed monitor lease")
        data = bytearray()
        while len(data) <= 4096:
            block = os.read(fd, 4097 - len(data))
            if not block:
                break
            data.extend(block)
        after = os.fstat(fd)
        if (len(data) > 4096 or after.st_nlink not in (0, 1)
                or (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) !=
                    (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)):
            raise Violation("Completed monitor lease changed in place/overflowed")
        return json.loads(data)
    finally:
        os.close(fd)


def _directory(path):
    path = Path(path)
    if not path.is_absolute() or path != path.resolve() or not stat.S_ISDIR(path.lstat().st_mode):
        raise Violation("Noncanonical process supervision directory")
    return path


def _write(path, value, *, exclusive=False, maximum=BOUNDS["json_bytes"]):
    path = Path(path)
    _directory(path.parent)
    data = (json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode("ascii")
    if len(data) > maximum:
        raise Violation("Process telemetry write overflow")
    if os.path.lexists(path):
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            _regular(fd, maximum)
        finally:
            os.close(fd)
    target = path if exclusive else path.with_name(path.name + ".tmp-" + str(os.getpid()))
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        if os.write(fd, data) != len(data):
            raise Violation("Short process telemetry write")
    finally:
        os.close(fd)
    if not exclusive:
        os.replace(target, path)


def _append(path, value, maximum, line_max=BOUNDS["json_bytes"]):
    _directory(Path(path).parent)
    data = (json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode("ascii")
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        info = _regular(fd, maximum)
        if len(data) > line_max or info.st_size + len(data) > maximum:
            raise Violation("Process event telemetry overflow")
        if os.write(fd, data) != len(data):
            raise Violation("Short process event write")
    finally:
        os.close(fd)


def _alias_binding(path, canonical):
    """Resolve only an explicitly supplied alias; bound and retain every link."""
    path = str(path)
    initial = Path(path)
    if (not initial.is_absolute() or str(initial) != path or ".." in initial.parts
            or path == str(canonical) or len(path) > 4096):
        raise ValueError("Require a distinct normalized absolute executable alias")
    pending, current, links = deque(initial.parts[1:]), Path("/"), []
    while pending:
        part = pending.popleft()
        if part == "..":
            current = current.parent
            continue
        if part == ".":
            continue
        candidate = current / part
        info = candidate.lstat()
        if stat.S_ISLNK(info.st_mode):
            if len(links) >= 32:
                raise Violation("Executable alias chain exceeds bound or loops")
            target = os.readlink(candidate)
            links.append(dict(path=str(candidate), stat=_stat(info), target=target))
            parts = Path(target).parts
            if Path(target).is_absolute():
                current, parts = Path("/"), parts[1:]
            pending.extendleft(reversed(parts))
        else:
            if pending and not stat.S_ISDIR(info.st_mode):
                raise Violation("Non-directory executable alias component")
            current = candidate
    if not links or str(current) != str(canonical):
        raise Violation("Executable alias does not resolve to its pinned canonical target")
    return dict(path=path, target=str(current), links=links)


def tool_pin(path, role, rules=(), *, aliases=()):
    """Preflight helper for the NEW authority's bootstrap, not monitor/cleanup."""
    path = Path(path).resolve(strict=True)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or not before.st_mode & 0o111 or before.st_size > 256 * 1024**2:
            raise ValueError("Require a bounded executable tool")
        with os.fdopen(os.dup(fd), "rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if _stat(before) != _stat(os.fstat(fd)):
            raise ValueError("Tool changed during preflight")
    finally:
        os.close(fd)
    if (not isinstance(aliases, (list, tuple)) or len(aliases) > 8
            or len(set(map(str, aliases))) != len(aliases)):
        raise ValueError("Require at most eight distinct explicit executable aliases")
    bindings = [_alias_binding(alias, path) for alias in aliases]
    if _stat(os.stat(path, follow_symlinks=False)) != _stat(before):
        raise Violation("Canonical executable changed during alias preflight")
    return dict(path=str(path), role=role, stat=_stat(before), sha256=digest, rules=list(rules), aliases=bindings)


def supervision_policy(tools, environment=None):
    return dict(version=VERSION, max_workers=1, max_application_processes=2,
        startup_s=15, freshness_s=3, snapshot_s=1, runtime_helper_s=2, phases=list(PHASES), bounds=dict(BOUNDS),
        tools=tools, environment=dict(ENVIRONMENT) if environment is None else environment)


def validate_policy(policy, *, preflight=True):
    if not isinstance(policy, dict) or set(policy) != set(supervision_policy({})):
        raise ValueError("Require exact strict process policy schema")
    expected = supervision_policy(policy["tools"], policy["environment"])
    if json.dumps(policy, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError("Require frozen strict process bounds/caps/version")
    env = policy["environment"]
    if not isinstance(env, dict) or any(env.get(k) != v for k, v in ENVIRONMENT.items()) or any(
            not isinstance(k, str) or not isinstance(v, str) or len(k) > 128 or len(v) > 4096 for k, v in env.items()):
        raise ValueError("Require serial compiler environment pins")
    tools = policy["tools"]
    if not isinstance(tools, dict) or not 4 <= len(tools) <= 32:
        raise ValueError("Require explicit executable/interpreter pins")
    roles = set()
    for name, pin in tools.items():
        if (not isinstance(name, str) or re.fullmatch(r"[a-z][a-z0-9_]{0,63}", name) is None
                or not isinstance(pin, dict) or set(pin) != {"path", "role", "stat", "sha256", "rules", "aliases"}
                or pin["role"] not in ROLES or not isinstance(pin["path"], str)
                or not Path(pin["path"]).is_absolute() or Path(pin["path"]) != Path(pin["path"]).resolve()
                or re.fullmatch("[0-9a-f]{64}", pin["sha256"]) is None
                or set(pin["stat"]) != {"dev", "ino", "size", "mtime_ns", "ctime_ns", "mode"}
                or any(type(v) is not int or v < 0 for v in pin["stat"].values())):
            raise ValueError("Invalid process tool pin")
        aliases = pin["aliases"]
        if not isinstance(aliases, list) or len(aliases) > 8:
            raise ValueError("Unbounded executable aliases")
        names = set()
        for alias in aliases:
            if (not isinstance(alias, dict) or set(alias) != {"path", "target", "links"}
                    or not isinstance(alias["path"], str) or len(alias["path"]) > 4096
                    or not Path(alias["path"]).is_absolute() or str(Path(alias["path"])) != alias["path"]
                    or ".." in Path(alias["path"]).parts or alias["path"] in names
                    or alias["path"] == pin["path"] or alias["target"] != pin["path"]
                    or not isinstance(alias["links"], list) or not 1 <= len(alias["links"]) <= 32):
                raise ValueError("Invalid explicit executable alias")
            names.add(alias["path"])
            for link in alias["links"]:
                if (not isinstance(link, dict) or set(link) != {"path", "stat", "target"}
                        or not isinstance(link["path"], str) or not Path(link["path"]).is_absolute()
                        or not isinstance(link["target"], str) or not 0 < len(link["target"]) <= 4096
                        or not isinstance(link["stat"], dict) or set(link["stat"]) != set(pin["stat"])
                        or any(type(v) is not int or v < 0 for v in link["stat"].values())
                        or not stat.S_ISLNK(link["stat"]["mode"])):
                    raise ValueError("Invalid executable alias link binding")
        roles.add(pin["role"])
        if not isinstance(pin["rules"], list) or len(pin["rules"]) > 64:
            raise ValueError("Unbounded tool rules")
        if pin["role"] == "tracer":
            if pin["path"] != "/usr/bin/strace" or pin["rules"]:
                raise ValueError("Require pinned native strace control plane")
        elif not pin["rules"]:
            raise ValueError("No arbitrary executable/helper exemptions")
        for rule in pin["rules"]:
            if (not isinstance(rule, dict) or set(rule) != {"modes", "phases", "argv"}
                    or not isinstance(rule["modes"], list) or not rule["modes"]
                    or any(not isinstance(m, str) or not m or len(m) > 64 for m in rule["modes"])
                    or not isinstance(rule["phases"], list) or not rule["phases"]
                    or any(p not in PHASES for p in rule["phases"])
                    or not isinstance(rule["argv"], list) or not 1 <= len(rule["argv"]) <= 64):
                raise ValueError("Invalid mode/phase/argv tool rule")
            for arg in rule["argv"]:
                if isinstance(arg, str) and len(arg) <= 4096:
                    continue
                if not isinstance(arg, dict) or len(arg) != 1:
                    raise ValueError("Invalid constrained tool argument")
                if "one_of" in arg:
                    values = arg["one_of"]
                    valid = isinstance(values, list) and 0 < len(values) <= 32 and all(
                        isinstance(v, str) and len(v) <= 4096 for v in values)
                elif "integer" in arg:
                    values = arg["integer"]
                    valid = isinstance(values, list) and len(values) == 2 and all(type(v) is int for v in values) and values[0] <= values[1]
                elif "output_path_suffix" in arg:
                    valid = isinstance(arg["output_path_suffix"], str) and re.fullmatch(r"\.[A-Za-z0-9_.-]{1,32}", arg["output_path_suffix"]) is not None
                elif "output_path" in arg:
                    valid = arg["output_path"] is True
                elif "frame_select" in arg:
                    values = arg["frame_select"]
                    valid = (isinstance(values, list) and len(values) == 2 and all(type(v) is int for v in values)
                        and 0 <= values[0] <= values[1] <= 359)
                else:
                    valid = False
                if not valid:
                    raise ValueError("Invalid constrained tool argument")
        if preflight:
            actual = tool_pin(pin["path"], pin["role"], pin["rules"], aliases=[a["path"] for a in aliases])
            if actual != pin:
                raise Violation("Executable hash/stat preflight binding changed: " + name)
    if not {"launcher", "worker", "guardian", "tracer"} <= roles:
        raise ValueError("Pin launcher, worker, guardian and tracer explicitly")
    return policy


def process_identity(pid):
    """Double-read start ticks around proc fields to reject PID-reuse races."""
    sample_start_wall = time.time()
    root = Path("/proc") / str(pid)
    def fields():
        return read_bounded(root / "stat", BOUNDS["proc_bytes"], proc=True).rsplit(b")", 1)[1].split()
    first = fields()
    if first[0] in (b"Z", b"X"):
        raise ProcessLookupError(pid)
    executable = os.readlink(root / "exe")
    info = os.stat(root / "exe")
    command = read_bounded(root / "cmdline", BOUNDS["proc_bytes"], proc=True).rstrip(b"\0").split(b"\0")
    env = read_bounded(root / "environ", BOUNDS["proc_bytes"], proc=True).split(b"\0")
    token = next((v.split(b"=", 1)[1].decode("ascii") for v in env if v.startswith((TOKEN + "=").encode())), None)
    cgroup = read_bounded(root / "cgroup", 8192, proc=True).decode("ascii")
    last = fields()
    if first[19] != last[19]:
        raise Violation("PID identity changed during process proof")
    if last[0] in (b"Z", b"X"):
        raise ProcessLookupError(pid)
    ticks = os.sysconf("SC_CLK_TCK")
    start = int(first[19]) / ticks
    wall_before, observed_clock = time.time(), clock()
    wall_after = time.time()
    creation_bounds = [wall_before - observed_clock + start, wall_after - observed_clock + start + 1 / ticks]
    return dict(pid=int(pid), process_start=start, creation_clock=start,
        creation_time_utc=creation_bounds[0], creation_time_utc_bounds=creation_bounds,
        ppid=int(last[1]), pgid=int(last[2]), sid=int(last[3]), exe=executable,
        exe_stat=_stat(info), cmdline=[v.decode("ascii") for v in command], token=token,
        rss_bytes=int(last[21]) * os.sysconf("SC_PAGE_SIZE"),
        cpu_user_s=int(last[11]) / ticks, cpu_system_s=int(last[12]) / ticks,
        cgroups=cgroup, first_observed_clock=clock(), last_observed_clock=clock(),
        first_observed_time_utc=time.time(), last_observed_time_utc=time.time(),
        sample_start_wall=sample_start_wall,
        gpu_memory=dict(status="unavailable", bytes=None, reason="No dependency-free per-PID NVML provider; total-device graphics remains mandatory"))


_CSTRING = r'"(?:[^"\\]|\\.)*"'


class NativeTrace:
    """Bounded incremental reads; preserve native lines, including vanished PIDs."""
    def __init__(self, output, worker_pid):
        self.output, self.worker_pid = Path(output), worker_pid
        self.files, self.events, self.unfinished = {}, [], {}
        self.total_bytes = self.total_lines = 0

    def drain(self, *, final=False):
        paths = []
        with os.scandir(self.output) as entries:
            for entry in entries:
                if entry.name.startswith("process-trace."):
                    if re.fullmatch(r"process-trace\.[1-9][0-9]*", entry.name) is None:
                        raise Violation("Unknown native trace file identity")
                    paths.append(Path(entry.path))
                    if len(paths) > BOUNDS["trace_files"]:
                        raise Violation("Native trace file overflow")
        if set(self.files) - set(paths):
            raise Violation("Native trace file disappeared")
        pending, size, read_size = [], 0, 0
        for path in sorted(paths):
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            try:
                info = _regular(fd, BOUNDS["trace_bytes"])
                size += info.st_size
                old = self.files.get(path, (info.st_dev, info.st_ino, 0, b""))
                if old[:2] != (info.st_dev, info.st_ino) or info.st_size < old[2]:
                    raise Violation("Native trace replaced/truncated")
                amount = info.st_size - old[2]
                read_size += amount
                if amount + self.total_bytes > BOUNDS["trace_bytes"] or read_size > BOUNDS["read_bytes"]:
                    raise Violation("Native trace read/total overflow")
                os.lseek(fd, old[2], os.SEEK_SET)
                data = bytearray(old[3])
                remaining = amount
                while remaining:
                    block = os.read(fd, min(65536, remaining))
                    if not block:
                        raise Violation("Short native trace read")
                    data.extend(block)
                    remaining -= len(block)
                self.total_bytes += amount
                lines = bytes(data).split(b"\n")
                if any(len(line) > BOUNDS["line_bytes"] for line in lines):
                    raise Violation("Native trace line overflow")
                if final and lines[-1]:
                    raise Violation("Incomplete final native trace line")
                self.files[path] = (info.st_dev, info.st_ino, info.st_size, lines[-1])
                for line in lines[:-1]:
                    self.total_lines += 1
                    if self.total_lines > BOUNDS["trace_lines"]:
                        raise Violation("Native trace record overflow")
                    event = self._parse(int(path.suffix[1:]), line.decode("ascii"))
                    if event is not None:
                        pending.append(event)
            finally:
                os.close(fd)
        if size > BOUNDS["trace_bytes"]:
            raise Violation("Native trace total size overflow")
        self.events.extend(pending)
        if final and any(re.match(r"(?:fork|vfork|clone|clone3|execve|execveat)\(", text) for _, text in self.unfinished.values()):
            raise Violation("Incomplete final native process syscall")
        return pending

    def _parse(self, pid, line):
        match = re.fullmatch(r"([0-9]+\.[0-9]+)\s+(.*)", line)
        if match is None:
            raise Violation("Unparseable native process trace")
        wall, text = float(match[1]), match[2]
        if "<unfinished ...>" in text:
            if pid in self.unfinished:
                raise Violation("Nested unfinished process syscall")
            self.unfinished[pid] = (wall, text.replace("<unfinished ...>", ""))
            return None
        if text.startswith("<... "):
            resumed = re.fullmatch(r"<\.\.\. (\w+) resumed>(.*)", text)
            before = self.unfinished.pop(pid, None)
            if resumed is None or before is None or not before[1].startswith(resumed[1] + "("):
                raise Violation("Unpaired native process syscall")
            wall, prefix = before
            text = prefix + resumed[2]
        event = dict(pid=pid, wall_time=wall, raw=text)
        if text.startswith("--- "):
            return None
        if text.startswith("+++ exited with ") or text.startswith("+++ killed by "):
            code = re.fullmatch(r"\+\+\+ exited with ([0-9]+) \+\+\+", text)
            return event | dict(kind="exit", exit_code=int(code[1]) if code else None,
                exit_signal=None if code else text)
        call = re.match(r"(\w+)\(", text)
        if call is None:
            raise Violation("Unknown native trace record")
        name = call[1]
        if name in ("fork", "vfork", "clone", "clone3"):
            result = re.search(r"\)\s+=\s+(-?[0-9]+)", text)
            if result is None:
                raise Violation("Missing native child identity")
            if int(result[1]) <= 0:
                return None
            duration = re.search(r"<([0-9]+\.[0-9]+)>$", text)
            return event | dict(kind="birth", child=int(result[1]), thread="CLONE_THREAD" in text,
                birth_end_wall=wall + (float(duration[1]) if duration else 0.))
        if name in ("execve", "execveat"):
            expression = (r"execve\((" + _CSTRING + r"), \[(.*?)\], " if name == "execve" else
                r"execveat\(AT_FDCWD, (" + _CSTRING + r"), \[(.*?)\], ")
            args = re.match(expression, text)
            if args is None or re.search(r"\)\s+=\s+(?:0|-1\b)", text) is None:
                raise Violation("Unresolved/truncated native exec identity")
            words, end = [], 0
            for word in re.finditer(_CSTRING, args[2]):
                if args[2][end:word.start()].strip(" ,"):
                    raise Violation("Truncated native exec argv")
                words.append(ast.literal_eval(word[0]))
                end = word.end()
            if args[2][end:].strip(" ,") or not words or len(words) > 64:
                raise Violation("Truncated/unbounded native exec argv")
            duration = re.search(r"<([0-9]+\.[0-9]+)>$", text)
            return event | dict(kind="exec", exe=ast.literal_eval(args[1]), argv=words,
                exec_end_wall=wall + (float(duration[1]) if duration else 0.),
                success=re.search(r"\)\s+=\s+0\b", text) is not None)
        if name in ("exit", "exit_group"):
            code = re.match(r"(?:exit|exit_group)\(([0-9]+)\)", text)
            return event | dict(kind="exit_intent", exit_code=int(code[1]) if code else None)
        if name == "wait4":
            result = re.search(r"\)\s+=\s+(-?[0-9]+)", text)
            if result is None or int(result[1]) <= 0 or not re.search(r"WIFEXITED|WIFSIGNALED", text):
                return None
            usage = dict(status="unavailable", scope="child_and_reaped_descendants",
                cpu_user_s=None, cpu_system_s=None, max_rss_bytes=None)
            for field, key in (("ru_utime", "cpu_user_s"), ("ru_stime", "cpu_system_s")):
                value = re.search(field + r"=\{tv_sec=([0-9]+),\s*tv_usec=([0-9]+)\}", text)
                if value:
                    if int(value[2]) >= 1000000:
                        raise Violation("Invalid native wait4 rusage")
                    usage[key] = int(value[1]) + int(value[2]) / 1000000
            peak = re.search(r"\bru_maxrss=([0-9]+)\b", text)
            if peak:
                usage["max_rss_bytes"] = int(peak[1]) * 1024  # Linux reports KiB, not instantaneous RSS.
            if any(usage[key] is not None for key in ("cpu_user_s", "cpu_system_s", "max_rss_bytes")):
                usage["status"] = "available" if all(usage[key] is not None for key in ("cpu_user_s", "cpu_system_s")) else "partial"
            duration = re.search(r"<([0-9]+\.[0-9]+)>$", text)
            return event | dict(kind="wait", child=int(result[1]), rusage=usage,
                return_wall=wall + (float(duration[1]) if duration else 0.))
        if name not in {"waitid", "waitpid", "getpid", "getppid", "kill", "tgkill", "tkill"}:
            raise Violation("Unsupported native process syscall: " + name)
        return None


class ProcessSupervisionMixin:
    """Must precede contact.Supervisor; never installs global Popen hooks."""
    def __init__(self, directory=None, authorization=None):
        authority = self.canonical_authorization if authorization is None else authorization
        rules = _json(authority)
        self.initialize_process_supervision(rules)
        super().__init__(directory, authorization)

    def initialize_process_supervision(self, rules):
        """For a prospective constructor that cannot adopt old authority IDs."""
        if type(rules.get("max_workers")) is not int or rules["max_workers"] != 1 or type(rules.get("max_application_processes")) is not int or rules["max_application_processes"] != 2:
            raise ValueError("Retain one worker and max_application_processes=2")
        self.process_policy = validate_policy(rules.get("supervision_policy"))
        self._process_states, self._lease_cache = {}, {}

    def _output(self, job):
        if (not isinstance(job.get("id"), str) or re.fullmatch(r"[0-9a-f]{32}", job["id"]) is None
                or Path(job["output"]) != Path(self.directory) / job["id"]):
            raise Violation("Non-job-scoped process supervision output")
        return _directory(job["output"])

    def _state(self, job):
        self._output(job)
        return self._process_states.setdefault(job["id"], dict(records={}, event_count=0,
            sequence=0, last_snapshot=-math.inf, membership=None, completed=False,
            finished={}, recent_records=deque(maxlen=BOUNDS["recent"]),
            query_recent=deque(maxlen=BOUNDS["recent"]), query_count=0, query_peak_rss_bytes=0,
            last_query_summary=-math.inf))

    def _event(self, job, value):
        state = self._state(job)
        state["event_count"] += 1
        if state["event_count"] > BOUNDS["events"]:
            raise Violation("Process event count overflow")
        _append(self._output(job) / ("process-events-" + str(os.getpid()) + ".jsonl"),
            dict(job=job["id"], observer_pid=os.getpid(), clock=clock(), **value), BOUNDS["event_bytes"])

    def _expand(self, value, job):
        values = dict(output=job["output"], job=job["id"], request=str(Path(job["output"]) / "request.json"),
            directory=str(self.directory), authorization=str(self.authorization),
            pid=str(job.get("pid", "")), guardian_pid=str(job.get("watchdog_pid", "")))
        if "{owned}" in value:
            keys = ("id", "pid", "process_start", "started_clock", "owner_pid", "owner_start", "boot_id", "runtime_cap_s", "output")
            values["owned"] = json.dumps({key: job[key] for key in keys})
        return re.sub(r"\{(output|job|request|directory|authorization|pid|guardian_pid|owned)\}",
            lambda match: values[match[1]], value)

    def _argv(self, pattern, argv, job):
        if len(pattern) != len(argv):
            return False
        for expected, actual in zip(pattern, argv):
            if isinstance(expected, str):
                good = actual == self._expand(expected, job)
            elif "one_of" in expected:
                good = actual in [self._expand(v, job) for v in expected["one_of"]]
            elif "integer" in expected:
                good = re.fullmatch(r"-?(0|[1-9][0-9]{0,9})", actual) is not None and expected["integer"][0] <= int(actual) <= expected["integer"][1]
            elif "output_path_suffix" in expected:
                path = Path(actual)
                good = path.is_absolute() and path == path.resolve() and path.is_relative_to(job["output"]) and path != Path(job["output"]) and actual.endswith(expected["output_path_suffix"])
            elif "output_path" in expected:
                path, root = Path(actual), Path(job["output"]) / "compiler-tmp"
                try:
                    good = (expected["output_path"] is True and path.is_absolute() and actual == str(path)
                        and path == path.resolve() and path.is_relative_to(root) and path != root)
                    if good:
                        try:
                            info = path.lstat()
                        except FileNotFoundError:
                            pass  # The cubin may not exist yet, or a traced temp file was already removed.
                        else:
                            good = stat.S_ISREG(info.st_mode) and info.st_nlink == 1
                except (OSError, RuntimeError, ValueError):
                    good = False
            elif "frame_select" in expected:
                match = re.fullmatch(r"select=eq\(n\\,(0|[1-9][0-9]{0,2})\)", actual)
                good = match is not None and expected["frame_select"][0] <= int(match[1]) <= expected["frame_select"][1]
            else:
                good = False
            if not good:
                return False
        return True

    def _pin(self, exe, argv, role, job, phase, info=None):
        matches = []
        for name, pin in self.process_policy["tools"].items():
            aliases = pin["aliases"]
            if pin["role"] != role or exe not in [pin["path"], *(a["path"] for a in aliases)]:
                continue
            for alias in aliases:
                if alias["path"] == exe or argv and alias["path"] == argv[0]:
                    try:
                        actual = _alias_binding(alias["path"], pin["path"])
                    except (OSError, ValueError) as exc:
                        raise Violation("Executable alias binding unavailable: " + name) from exc
                    if actual != alias:
                        raise Violation("Executable alias link metadata changed: " + name)
            if _stat(os.stat(pin["path"], follow_symlinks=False)) != pin["stat"] or info is not None and info != pin["stat"]:
                raise Violation("Live executable stat binding changed: " + name)
            if any(job["config"]["mode"] in rule["modes"] and phase in rule["phases"] and self._argv(rule["argv"], argv, job) for rule in pin["rules"]):
                matches.append((name, pin))
        if len(matches) != 1:
            raise Violation("Unknown/ambiguous executable or mode/phase/args mismatch: " + role + " " + str(argv))
        return matches[0]

    def worker_environment(self, job, env):
        self._output(job)
        return dict(env) | self.process_policy["environment"]

    def prepare_worker(self, job):
        """Worker-side ptrace consent before WorkerBudget and all backend imports."""
        self._output(job)
        deadline = time.monotonic() + self.process_policy["startup_s"]
        while True:
            live = self.get(job["id"])
            stage.base.WorkerBudget.verify_request(job, live)
            if live.get("pid") is None or live.get("process_start") is None:
                if time.monotonic() >= deadline:
                    raise Violation("Published worker identity timeout")
                time.sleep(.02)
                continue
            own = process_identity(os.getpid())
            if (own["pid"] != live.get("pid") or own["process_start"] != live.get("process_start")
                    or own["ppid"] != live.get("owner_pid") or own["token"] != job["id"]
                    or not stage.base.alive(live.get("owner_pid", -1), live.get("owner_start", -1))):
                raise Violation("Exact worker/launcher/token identity proof missing")
            if live.get("watchdog_pid") and live.get("watchdog_start") is not None:
                guardian = process_identity(live["watchdog_pid"])
                if guardian["process_start"] != live["watchdog_start"] or guardian["ppid"] != live["owner_pid"] or guardian["token"] is not None:
                    raise Violation("Published guardian identity differs")
                self._pin(guardian["exe"], guardian["cmdline"], "guardian", live, "startup", guardian["exe_stat"])
                if any(os.environ.get(k) != v for k, v in self.process_policy["environment"].items()):
                    raise Violation("Worker compiler environment differs from authority")
                libc = ctypes.CDLL(None, use_errno=True)
                if libc.prctl(0x59616D61, guardian["pid"], 0, 0, 0) != 0:
                    raise Violation("PR_SET_PTRACER failed: " + str(ctypes.get_errno()))
                _write(self._output(job) / "trace-permission.json", dict(schema=VERSION,
                    job=job["id"], pid=own["pid"], process_start=own["process_start"],
                    owner_pid=live["owner_pid"], owner_start=live["owner_start"],
                    watchdog_pid=guardian["pid"], watchdog_start=guardian["process_start"], clock=clock()), exclusive=True)
                self._known[job["id"]] = live
                self.phase(live, "startup")
                return
            if time.monotonic() >= deadline:
                raise Violation("Published guardian ptrace identity timeout")
            time.sleep(.02)

    def phase(self, job, name):
        if "pid" not in job:
            self._output(job)
            job = self._known.get(job["id"], job)
        if name not in self.process_policy["phases"] or os.getpid() != job.get("pid"):
            raise Violation("Unknown phase or non-worker phase publisher")
        state = self._state(job)
        sequence = state.get("phase_sequence", 0) + 1
        if sequence > BOUNDS["phase_events"]:
            raise Violation("Phase telemetry overflow")
        own = process_identity(os.getpid())
        if own["process_start"] != job["process_start"]:
            raise Violation("Phase publisher PID identity changed")
        event = dict(job=job["id"], pid=own["pid"], process_start=own["process_start"],
            sequence=sequence, name=name, clock=clock(), wall_time=time.time())
        _append(self._output(job) / "phase-events.jsonl", event, BOUNDS["phase_bytes"], 4096)
        _write(self._output(job) / "current-phase.json", event, maximum=4096)
        state["phase_sequence"] = sequence

    def _phases(self, job):
        data = read_bounded(self._output(job) / "phase-events.jsonl", BOUNDS["phase_bytes"])
        lines = data.splitlines()
        if not data.endswith(b"\n") or not 1 <= len(lines) <= BOUNDS["phase_events"]:
            raise Violation("Incomplete/overflowed phase history")
        events = [json.loads(line) for line in lines]
        for index, event in enumerate(events):
            if (event["job"] != job["id"] or event["pid"] != job["pid"] or event["process_start"] != job["process_start"]
                    or event["sequence"] != index + 1 or event["name"] not in PHASES
                    or not math.isfinite(event["wall_time"]) or not math.isfinite(event["clock"])
                    or index and (event["wall_time"] < events[index - 1]["wall_time"] or event["clock"] < events[index - 1]["clock"])):
                raise Violation("Unknown phase identity/order")
        return events

    def _attach(self, job):
        state = self._state(job)
        if job.get("watchdog_pid") != os.getpid() or stage.base.process_start(os.getpid()) != job.get("watchdog_start"):
            raise Violation("Only exact published guardian may trace")
        if any(os.environ.get(k) != v for k, v in self.process_policy["environment"].items()):
            raise Violation("Guardian environment differs from explicit authority pins")
        deadline = time.monotonic() + self.process_policy["startup_s"]
        permission = self._output(job) / "trace-permission.json"
        while not os.path.lexists(permission) or not os.path.lexists(self._output(job) / "current-phase.json"):
            if time.monotonic() >= deadline or not stage.base.alive(job["pid"], job["process_start"]):
                raise Violation("Native trace permission handshake unavailable")
            time.sleep(.02)
        proof = _json(permission, 4096)
        if proof.get("schema") != VERSION or proof.get("job") != job["id"] or any(proof.get(k) != job[k] for k in
                ("pid", "process_start", "owner_pid", "owner_start", "watchdog_pid", "watchdog_start")):
            raise Violation("Native trace permission identity mismatch")
        if type(proof.get("clock")) not in (int, float) or not 0 <= clock() - proof["clock"] <= self.process_policy["startup_s"]:
            raise Violation("Stale native trace permission")
        tracer_pins = [p for p in self.process_policy["tools"].values() if p["role"] == "tracer"]
        if len(tracer_pins) != 1 or _stat(os.stat(tracer_pins[0]["path"])) != tracer_pins[0]["stat"]:
            raise Violation("Unknown native tracer executable")
        if any(p.name.startswith("process-trace.") for p in self._output(job).iterdir()):
            raise Violation("Refuse preexisting native trace")
        command = [tracer_pins[0]["path"], "-ff", "-qq", "-ttt", "-T", "-s512", "-e", "trace=process",
            "-o", str(self._output(job) / "process-trace"), "-p", str(job["pid"])]
        env = dict(os.environ)
        env.pop(TOKEN, None)
        error_path = self._output(job) / "process-trace-stderr"
        fd = os.open(error_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        try:
            state["tracer"] = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL, stderr=fd, close_fds=True)
        finally:
            os.close(fd)
        state["tracer_start"] = stage.base.process_start(state["tracer"].pid)
        state["trace"] = NativeTrace(self._output(job), job["pid"])
        while True:
            status = read_bounded(Path("/proc") / str(job["pid"]) / "status", BOUNDS["proc_bytes"], proc=True)
            attached = re.search(rb"^TracerPid:\s+(\d+)$", status, re.MULTILINE)
            if attached and int(attached[1]) == state["tracer"].pid:
                self._event(job, dict(kind="native_trace_attached", tracer_pid=state["tracer"].pid,
                    tracer_start=state["tracer_start"], command=command, permission=proof))
                return
            if state["tracer"].poll() is not None or time.monotonic() >= deadline:
                error = read_bounded(error_path, 8192).decode("ascii", "replace")
                raise Violation("Native ptrace attachment unavailable (fail closed): " + error)
            time.sleep(.01)

    def watch(self, identity, cached=None):
        job = cached or self._known.get(identity)
        try:
            job = (job or self.get(identity)) | dict(watchdog_pid=os.getpid(), watchdog_start=stage.base.process_start(os.getpid()))
            self._attach(job)
        except BaseException as exc:
            try:
                if job is not None:
                    self.cleanup(job)
            finally:
                self.record_hard_stop(identity, "Native process supervision startup: " + str(exc))
            return
        return super().watch(identity, cached=job)

    def _observation_epoch(self, job, node, record, nodes):
        """A proc image is either the current exec or a timed, known transition."""
        successful = [e for e in node["execs"] if e["success"]]
        if not successful:
            return False
        latest = successful[-1]
        if record["exe"] == latest.get("canonical_exe", latest["exe"]) and record["cmdline"] == latest["argv"]:
            self._pin(record["exe"], record["cmdline"], node["authorized_exec_role"], job,
                node["phase"], record["exe_stat"])
            record["exec_epoch"] = latest["wall_time"]
            return True
        parent = self._process_states[job["id"]]["records"].get(nodes[node["parent"]]["tgid"])
        images = [(e.get("canonical_exe", e["exe"]), e["argv"]) for e in successful]
        if parent:
            images.append((parent["exe"], parent["cmdline"]))
        observed_at = record.get("sample_start_wall", record["last_observed_time_utc"])
        if (observed_at <= latest.get("exec_end_wall", latest["wall_time"])
                and any(record["exe"] == exe for exe, _ in images)
                and any(record["cmdline"] == argv for _, argv in images)):
            record["exec_epoch"] = "pre_exec_or_cross_exec_sample"
            return False
        raise Violation("Unknown native exec/proc image or argv mismatch")

    def _query_update(self, job, state, owned, record=None, *, flush=False):
        """One exact outstanding query, eight recent proofs, coalesced counters."""
        previous = state.get("query_current")
        identity = None if owned is None else (owned[0].pid, owned[1])
        if previous and (identity != previous["identity"] or previous["process"].poll() is not None):
            if not previous["finalized"]:
                try:
                    if previous["process"].poll() is None:
                        previous["process"].wait(timeout=max(0., previous["deadline"] - time.monotonic()))
                except subprocess.TimeoutExpired as exc:
                    raise Violation("Previous owned graphics query still live") from exc
                proof = dict(previous["record"], completed_clock=clock())
                state["query_recent"].append(proof)
                state["query_count"] += 1
                state["query_peak_rss_bytes"] = max(state["query_peak_rss_bytes"], proof.get("peak_rss_bytes") or proof.get("rss_bytes") or 0)
                previous["finalized"] = True
            if identity != previous["identity"]:
                state.pop("query_current", None)
                previous = None
        if owned is not None and record is not None:
            if previous is None:
                state["query_current"] = previous = dict(identity=identity, process=owned[0],
                    deadline=owned[2], record=dict(record), finalized=False)
            elif not previous["finalized"]:
                peak = max(previous["record"].get("peak_rss_bytes") or previous["record"].get("rss_bytes") or 0,
                    record.get("rss_bytes") or 0)
                previous["record"] = dict(record, peak_rss_bytes=peak)
            if owned[0].poll() is not None and not previous["finalized"]:
                self._query_update(job, state, owned)
        now = clock()
        if state["query_count"] != state.get("query_reported", 0) and (flush or now - state["last_query_summary"] >= BOUNDS["query_summary_s"]):
            self._event(job, dict(kind="query_summary", completed=state["query_count"],
                peak_sampled_rss_bytes=state["query_peak_rss_bytes"], recent=list(state["query_recent"])))
            state.update(last_query_summary=now, query_reported=state["query_count"])

    def _retire(self, job, state, nodes):
        for pid, node in nodes.items():
            if pid == job["pid"] or node["thread"] or not node.get("terminal_verified"):
                continue
            record = state["records"].get(pid)
            if record is None:
                continue
            self._observation_epoch(job, node, record, nodes)
            if record["token"] != job["id"] or record["ppid"] != nodes[node["parent"]]["tgid"]:
                raise Violation("Completed helper ancestry/token differs")
            record.update(classification=node["authorized_exec_role"], tool=node["tool"],
                exe_sha256_preflight=node["exe_sha256_preflight"],
                exit_wall_bounds=[record["last_observed_time_utc"], node["exit_wall"]])
            compact = {key: record[key] for key in ("pid", "process_start", "creation_time_utc_bounds",
                "first_observed_clock", "last_observed_clock", "last_observed_time_utc", "rss_bytes",
                "cpu_user_s", "cpu_system_s", "exec_epoch")}
            compact.update(classification=record["classification"], tool=node["tool"],
                birth_wall=node["birth_wall"], exit_wall=node["exit_wall"], parent_pid=node["parent"],
                worker_pid=job["pid"], worker_start=job["process_start"],
                peak_sampled_rss_bytes=record.get("peak_rss_bytes", record["rss_bytes"]))
            _append(self._output(job) / "process-history.jsonl", dict(job=job["id"], **compact), BOUNDS["history_bytes"])
            state["finished"][pid] = compact
            state["recent_records"].append(dict(record))
            del state["records"][pid]

    def _snapshot(self, job, state, records, rss):
        membership = tuple(sorted((pid, r["process_start"], r.get("classification"))
            for pid, r in records.items() if r.get("classification") != "query"))
        now = clock()
        if membership == state["membership"] and now - state["last_snapshot"] < self.process_policy["snapshot_s"]:
            return
        keys = ("pid", "process_start", "classification", "rss_bytes", "pgid", "token")
        memory = self.monitor_context["system_memory"]
        self._event(job, dict(kind="snapshot", records=[{key: r[key] for key in keys} for r in records.values()],
            total_rss_bytes=rss, last_sampled_rss_bytes=sum(r["rss_bytes"] for r in records.values()),
            system_memory={key: memory[key] for key in
                ("available_bytes", "effective_limit_bytes") if key in memory}))
        if membership != state["membership"]:
            self._event(job, dict(kind="membership", records=[r for r in records.values() if r.get("classification") != "query"]))
        active = dict(state["records"])
        for record in state["recent_records"]:
            active.setdefault(record["pid"], record)
        if len(active) > BOUNDS["active_records"]:
            raise Violation("Active/recent process record overflow")
        _write(self._output(job) / "process-snapshot.json", dict(schema=VERSION, job=job["id"],
            watchdog_pid=job["watchdog_pid"], watchdog_start=job["watchdog_start"], clock=now,
            records=list(active.values()), native_resource_coverage=state.get("native_resource_coverage", {}),
            query_completed=state["query_count"], query_recent=list(state["query_recent"]),
            peak_sampled_tree_rss_bytes=state.get("peak_sampled_tree_rss_bytes")))
        state.update(membership=membership, last_snapshot=now)

    def _rss_peak(self, job, state, rss):
        if rss <= state.get("peak_sampled_tree_rss_bytes", -1):
            return
        state["peak_sampled_tree_rss_bytes"] = rss
        # Fixed-size atomic state survives a normal guardian return before the
        # launcher's next SQL peak write. It never changes a ledger or receipt.
        if job.get("watchdog_pid") == os.getpid() and job.get("watchdog_start") == stage.base.process_start(os.getpid()):
            _write(self._output(job) / "process-rss-peak.json", dict(schema=VERSION, job=job["id"],
                pid=job["pid"], process_start=job["process_start"], watchdog_pid=job["watchdog_pid"],
                watchdog_start=job["watchdog_start"], clock=clock(), peak_sampled_tree_rss_bytes=rss), maximum=4096)

    def _native(self, job, *, final=False, _settle=0):
        state = self._state(job)
        if final:
            state.update(final_trace_read_complete=False, final_native_reconciled=False, native_causal_error=None)
        trace = state.get("trace")
        if trace is None:
            raise Violation("Missing native causal process capture")
        if trace.worker_pid != job["pid"] or trace.output != self._output(job):
            raise Violation("Native trace worker/job anchor differs")
        events = trace.drain(final=final)
        if final:
            state["final_trace_read_complete"] = True
        for event in events:
            self._event(job, dict(kind="native", evidence=event))
        phases = self._phases(job)
        nodes = {job["pid"]: dict(pid=job["pid"], parent=None, thread=False, exited=False,
            tgid=job["pid"], process_start=job["process_start"], identity_status="proc_verified",
            birth_wall=None, execs=[], classification="worker")}
        active = {job["pid"]}
        error = causal_error = None
        for event in sorted(trace.events, key=lambda e: (e.get("return_wall", e["wall_time"]),
                {"birth": 0, "exec": 1, "exit_intent": 2, "exit": 3, "wait": 4}[e["kind"]])):
            node = nodes.get(event["pid"])
            if node is None:
                error = error or "Unknown native process ancestry"
                causal_error = causal_error or "Unknown native process ancestry"
                continue
            if node["exited"]:
                error = error or "Native event after process exit (PID reuse)"
                causal_error = causal_error or "Native event after process exit (PID reuse)"
                continue
            if event["kind"] == "birth":
                if "CLONE_UNTRACED" in event["raw"]:
                    error = error or "Untraced native child creation is forbidden"
                    causal_error = causal_error or "Native capture excludes an untraced child"
                if event["child"] in nodes:
                    error = error or "Native PID reuse/duplicate identity"
                    causal_error = causal_error or "Native PID reuse/duplicate identity"
                    continue
                nodes[event["child"]] = dict(pid=event["child"], parent=event["pid"], thread=event["thread"],
                    tgid=node["tgid"] if event["thread"] else event["child"],
                    exited=False, birth_wall=event["wall_time"], birth_end_wall=event["birth_end_wall"],
                    process_start=(state["records"].get(event["child"]) or state["finished"].get(event["child"], {})).get("process_start"),
                    identity_status="proc_verified" if event["child"] in state["records"] or event["child"] in state["finished"] else "native_only_unverified",
                    execs=[], classification="thread" if event["thread"] else "unidentified")
                if not event["thread"]:
                    active.add(event["child"])
                    if len(active) > 2:
                        error = error or "Native overlapping helpers exceed max_application_processes=2"
            elif event["kind"] == "wait":
                child = nodes.get(event["child"])
                if (child is None or child["parent"] is None or child["thread"]
                        or nodes[child["parent"]]["tgid"] != node["tgid"] or "wait4_rusage" in child):
                    error = error or "Unknown/duplicate native wait4 child identity"
                    causal_error = causal_error or "Unknown/duplicate native wait4 child identity"
                else:
                    child["wait4_rusage"] = event["rusage"] | dict(observer_pid=event["pid"],
                        call_wall=event["wall_time"], return_wall=event["return_wall"])
                    if not child["exited"]:
                        # -qq suppresses normal +++ exit messages. A successful
                        # terminal wait4 is kernel proof of THIS child's exit.
                        child.update(exited=True, exit_wall=event["return_wall"], exit_source="native_wait4_reaped")
                        active.discard(event["child"])
            elif event["kind"] == "exit_intent":
                node["exit_entry_wall"] = event["wall_time"]
                node["exit_intent_code"] = event["exit_code"]
            elif event["kind"] == "exit":
                node.update(exited=True, exit_wall=event["wall_time"], exit_source="native_exit_event",
                    exit_code=event.get("exit_code"), exit_signal=event.get("exit_signal"))
                record = state["records"].get(event["pid"])
                if record is not None:
                    record["exit_wall_bounds"] = [record["last_observed_time_utc"], event["wall_time"]]
                active.discard(event["pid"])
            else:
                executable_event = dict(event)
                node["execs"].append(executable_event)
                phase = next((p["name"] for p in reversed(phases) if p["wall_time"] <= event["wall_time"]), None)
                matched = []
                for role in SERIAL:
                    try:
                        name, pin = self._pin(event["exe"], event["argv"], role, job, phase)
                        matched.append((name, pin))
                    except Violation:
                        pass
                if len(matched) != 1 or event["pid"] == job["pid"] or node["thread"]:
                    error = error or "Unknown native exec identity or phase/args mismatch"
                else:
                    executable_event["canonical_exe"] = matched[0][1]["path"]
                    node.update(classification=matched[0][1]["role"] if node["identity_status"] == "proc_verified" else "unverified_exec",
                        authorized_exec_role=matched[0][1]["role"], tool=matched[0][0],
                        exe_sha256_preflight=matched[0][1]["sha256"], exe_stat_preflight=matched[0][1]["stat"],
                        canonical_exe=matched[0][1]["path"], phase=phase)
        if len(nodes) > BOUNDS["identities"]:
            error = error or "Native process identity overflow"
            causal_error = causal_error or "Native process identity overflow"
        for node in nodes.values():
            if node.get("authorized_exec_role") == "runtime":
                duration = node.get("exit_wall", time.time()) - node["birth_wall"]
                if not 0 <= duration <= self.process_policy["runtime_helper_s"]:
                    error = error or "Bounded runtime helper duration exceeded"
        for pid, node in nodes.items():
            record = state["records"].get(pid) or state["finished"].get(pid)
            if node["thread"] or pid == job["pid"]:
                continue
            if not node["exited"] and "exit_entry_wall" in node:
                # -qq omits the exit notification, and a parent need not reap
                # immediately. A matching kernel zombie plus the native exit
                # syscall is terminal proof; a cached live record alone is not.
                try:
                    fields = read_bounded(Path("/proc") / str(pid) / "stat", BOUNDS["proc_bytes"], proc=True).rsplit(b")", 1)[1].split()
                    if fields[0] in (b"Z", b"X"):
                        start = int(fields[19]) / os.sysconf("SC_CLK_TCK")
                        observed = time.time() - clock() + start
                        if (record is not None and start != record["process_start"]
                                or observed > node["birth_end_wall"] or observed + 1 / os.sysconf("SC_CLK_TCK") < node["birth_wall"]):
                            raise Violation("Terminal native/proc PID reuse")
                        node.update(exited=True, exit_wall=time.time(), exit_source="native_exit_and_kernel_zombie")
                        active.discard(pid)
                except (FileNotFoundError, ProcessLookupError, PermissionError):
                    pass
            node["terminal_verified"] = bool(node["exited"] and node.get("authorized_exec_role") in SERIAL
                and node["execs"] and all(e["success"] for e in node["execs"]))
            if record is None:
                if (node["exited"] and node.get("authorized_exec_role") in SERIAL and node["execs"]
                        and all(e["success"] for e in node["execs"])):
                    node.update(identity_status="native_lifetime_verified", classification=node["authorized_exec_role"],
                        native_identity=dict(job=job["id"], worker_pid=job["pid"], worker_start=job["process_start"],
                            pid=pid, parent_pid=node["parent"], parent_tgid=nodes[node["parent"]]["tgid"],
                            birth_wall_bounds=[node["birth_wall"], min(node["birth_end_wall"], node["execs"][0]["wall_time"])],
                            exec_wall=[e["wall_time"] for e in node["execs"]],
                            exit_wall_bounds=[node.get("exit_entry_wall", node["execs"][-1]["wall_time"]), node["exit_wall"]],
                            exit_evidence=node["exit_source"]),
                        exe=node["execs"][-1]["exe"], cmdline=node["execs"][-1]["argv"],
                        ownership_basis="authenticated_worker_native_lineage", token_status="not_sampled", cleanup_eligible=False,
                        resource_observation=dict(rss_status="not_sampled", rss_bytes=None,
                            cpu_status="unavailable", cpu_user_s=None, cpu_system_s=None, wait4_max_rss_bytes=None))
                    usage = node.get("wait4_rusage")
                    birth_bounds = node["native_identity"]["birth_wall_bounds"]
                    exit_bounds = node["native_identity"]["exit_wall_bounds"]
                    node["resource_observation"]["elapsed_wall_s_bounds"] = [
                        max(0., exit_bounds[0] - birth_bounds[1]), max(0., exit_bounds[1] - birth_bounds[0])]
                    if usage is not None:
                        node["resource_observation"].update(cpu_status=usage["status"], cpu_user_s=usage["cpu_user_s"],
                            cpu_system_s=usage["cpu_system_s"], wait4_max_rss_bytes=usage["max_rss_bytes"])
                continue
            # Tie the proc start tick to THIS native fork, not a recycled PID.
            lower, upper = record["creation_time_utc_bounds"]
            if upper < node["birth_wall"] or lower > node["birth_end_wall"]:
                node.update(identity_status="identity_mismatch", classification="unidentified")
                error = error or "Native birth/proc start identity mismatch (PID reuse)"
                causal_error = causal_error or "Native birth/proc start identity mismatch (PID reuse)"
        state["nodes"] = nodes
        state["native_causal_error"] = causal_error
        if final:
            state["final_native_reconciled"] = True
        if error:
            if error == "Unknown native process ancestry" and not final and _settle < 3:
                # -ff files are read sequentially; a child's exec can be flushed
                # just after its parent's fork file was read. Never approve the
                # orphan, but allow a bounded catch-up read before failing.
                time.sleep(.005)
                return self._native(job, _settle=_settle + 1)
            raise Violation(error)
        self._retire(job, state, nodes)
        reports = state.setdefault("native_lifetime_reports", {})
        for pid, node in nodes.items():
            if node["identity_status"] == "native_lifetime_verified" and (pid not in reports or reports[pid] != node.get("wait4_rusage")):
                self._event(job, dict(kind="native_lifetime_verified", identity=node["native_identity"],
                    classification=node["classification"], tool=node["tool"], exe=node["exe"], cmdline=node["cmdline"],
                    exe_stat_preflight=node["exe_stat_preflight"], exe_sha256_preflight=node["exe_sha256_preflight"],
                    phase=node["phase"], resource_observation=node["resource_observation"]))
                reports[pid] = node.get("wait4_rusage")
        descendants = [pid for pid, n in nodes.items() if pid != job["pid"] and not n["thread"]]
        native_only = [pid for pid, n in nodes.items() if n["identity_status"] == "native_lifetime_verified"]
        state["native_resource_coverage"] = dict(descendant_count=len(descendants),
            descendant_pids=descendants[-BOUNDS["recent"]:], native_only_exited_count=len(native_only),
            native_only_exited_pids=native_only[-BOUNDS["recent"]:], finalized_proc_count=len(state["finished"]),
            tool_exec_count=sum(len(n["execs"]) for pid, n in nodes.items() if pid != job["pid"] and not n["thread"]),
            history="Complete native trace and bounded process-history.jsonl; ID lists are recent only",
            rss_accounting="sampled_live_tree_enforced; native-only RSS not_sampled, never assumed zero")
        return nodes

    def members(self, job, *, exhaustive=False):
        found = {p.pid: p for p in super().members(job, exhaustive=exhaustive)}
        import psutil
        state = self._process_states.get(job.get("id"), {})
        for record in state.get("records", {}).values():
            node = state.get("nodes", {}).get(record["pid"])
            if node is not None and node["identity_status"] in {"identity_mismatch", "native_lifetime_verified"}:
                found.pop(record["pid"], None)
                continue
            owned_child = node is not None and not node["thread"] and record["pid"] != job.get("pid")
            if (owned_child or record.get("classification") in SERIAL | {"unidentified"}) and stage.base.alive(record["pid"], record["process_start"]):
                try:
                    found[record["pid"]] = psutil.Process(record["pid"])
                except psutil.NoSuchProcess:
                    pass
        return list(found.values())

    def _worker_finished(self, job, state):
        if not state["completed"] or stage.base.alive(job["pid"], job["process_start"]):
            return False
        if self.members(job, exhaustive=True):
            raise Violation("Worker exited with live application descendants")
        tracer = state.get("tracer")
        if tracer is None:
            raise Violation("Worker exit has no native tracer proof")
        try:
            result = tracer.wait(timeout=.1) if tracer.poll() is None else tracer.poll()
        except subprocess.TimeoutExpired as exc:
            raise Violation("Native worker exit confirmation did not complete") from exc
        if result != 0:
            raise Violation("Native tracer failed at worker exit")
        nodes = self._native(job, final=True)
        worker = nodes[job["pid"]]
        if (worker.get("exit_signal") or worker.get("exit_code", worker.get("exit_intent_code")) != 0
                or any(not n["thread"] and pid != job["pid"] and not n.get("terminal_verified") for pid, n in nodes.items())):
            raise Violation("Worker exit is not an authenticated normal native completion")
        state.update(worker_finished=True, usage_clock=None)
        return True

    def usage(self, job):
        """Entirely replaces Stage1.usage, including during graphics' query loop."""
        import psutil
        state = self._state(job)
        state["usage_clock"] = None
        tracer = state.get("tracer")
        if self._worker_finished(job, state):
            return self.monitor_context["total_rss_bytes"]
        if tracer is None or tracer.poll() is not None:
            if tracer is not None and self._worker_finished(job, state):
                return self.monitor_context["total_rss_bytes"]
            raise Violation("Native tracer stopped before completed monitor sample")
        _regular_fd = os.open(self._output(job) / "process-trace-stderr", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            _regular(_regular_fd, 8192)
        finally:
            os.close(_regular_fd)
        # Sample resources before interpreting helper identities, including failures.
        application = self.members(job, exhaustive=True)
        query = getattr(self, "_monitor_query", None)
        self._query_update(job, state, query)
        owner, guardian = psutil.Process(job["owner_pid"]), psutil.Process(job["watchdog_pid"])
        # The published worker must not depend on a racy psutil children scan.
        candidates = {p.pid for p in [owner, guardian, *application,
            *owner.children(recursive=True), *guardian.children(recursive=True)]} | {job["pid"]}
        root_starts = {job["owner_pid"]: job["owner_start"], job["pid"]: job["process_start"],
            job["watchdog_pid"]: job["watchdog_start"]}
        records, rss, missing = {}, 0, []
        for pid in candidates:
            record = None
            for attempt in range(4):
                try:
                    record = process_identity(pid)
                    gpu_hook = getattr(self, "process_gpu_memory", None)
                    if gpu_hook is not None:
                        record["gpu_memory"] = gpu_hook(record)
                    break
                except (FileNotFoundError, ProcessLookupError, PermissionError, psutil.NoSuchProcess):
                    # Exec/vfork can transiently hide proc fields. A living root
                    # still needs a complete fresh proof, not an exemption.
                    if pid in root_starts and stage.base.alive(pid, root_starts[pid]) and attempt < 3:
                        time.sleep(.005)
                        continue
                    break
            if record is None:
                missing.append(pid)
                continue
            old = state["records"].get(pid)
            if old is not None and old["process_start"] != record["process_start"]:
                raise Violation("Observed PID reuse in owned process tree")
            if old:
                record["first_observed_clock"] = old["first_observed_clock"]
                record["first_observed_time_utc"] = old["first_observed_time_utc"]
                record["peak_rss_bytes"] = max(old.get("peak_rss_bytes", old["rss_bytes"]), record["rss_bytes"])
            record["classification"] = {job["owner_pid"]: "launcher", job["pid"]: "worker",
                job["watchdog_pid"]: "guardian", tracer.pid: "tracer"}.get(pid, "unidentified")
            owned_query = query
            if owned_query is not None and pid == owned_query[0].pid:
                record["classification"] = "query"
            rss += record["rss_bytes"]
            records[pid] = record
        self._rss_peak(job, state, rss)
        self.monitor_context = dict(job=job["id"], total_rss_bytes=rss,
            application_pids=[p.pid for p in application], watchdog_pid=guardian.pid,
            tracer_pid=tracer.pid, system_memory=self.memory(),
            per_pid_gpu_memory="unavailable; inherited total-device graphics mandatory")
        state["records"].update({pid: record for pid, record in records.items() if record["classification"] != "query"})
        if len(state["records"]) > BOUNDS["active_records"]:
            raise Violation("Observed process identity telemetry overflow")
        if rss > self.rules["aggregate_cpu_tree_rss_bytes"]:
            raise Violation("Aggregate process-tree RSS hard limit (includes tracer/query)")
        app_pids = {job["pid"]} | {p.pid for p in application}
        observations = {pid: [record] for pid, record in records.items()}
        # A fork can occur between the exhaustive scan and the native read.
        # Bind newly traced children now, never approve them from argv alone.
        for attempt in range(4):
            nodes = self._native(job)
            for pid, node in nodes.items():
                if node["thread"] or pid == job["pid"]:
                    continue
                record = records.get(pid)
                if node.get("terminal_verified"):
                    continue
                if record is not None and node.get("authorized_exec_role") and self._observation_epoch(job, node, record, nodes):
                    app_pids.add(pid)
                    continue
                if node["exited"]:
                    continue
                try:
                    record = process_identity(pid)
                except (FileNotFoundError, ProcessLookupError, PermissionError):
                    continue
                previous = state["records"].get(pid)
                if previous is not None and previous["process_start"] != record["process_start"]:
                    raise Violation("Observed native child PID reuse")
                if previous:
                    record["first_observed_clock"] = previous["first_observed_clock"]
                    record["first_observed_time_utc"] = previous["first_observed_time_utc"]
                    record["peak_rss_bytes"] = max(previous.get("peak_rss_bytes", previous["rss_bytes"]), record["rss_bytes"])
                lower, upper = record["creation_time_utc_bounds"]
                if upper < node["birth_wall"] or lower > node["birth_end_wall"]:
                    raise Violation("Native birth/proc start identity mismatch (PID reuse)")
                if pid in records:
                    rss = max(rss, sum(r["rss_bytes"] for p, r in records.items() if p != pid) + record["rss_bytes"])
                else:
                    rss += record["rss_bytes"]
                observations.setdefault(pid, []).append(record)
                records[pid] = state["records"][pid] = record
                self._rss_peak(job, state, rss)
                node.update(process_start=record["process_start"], identity_status="proc_verified")
                if node.get("authorized_exec_role"):
                    node["classification"] = node["authorized_exec_role"]
                app_pids.add(pid)
            unsettled = any(not n["thread"] and pid != job["pid"] and (n["classification"] not in SERIAL or
                not n.get("terminal_verified") and (pid not in records or not n.get("execs") or
                    not self._observation_epoch(job, n, records[pid], nodes))) for pid, n in nodes.items())
            if not unsettled or attempt == 3:
                break
            # A vanished child's terminal wait4 may land just after this read.
            # No completed sample is published while its identity is incomplete.
            time.sleep(.005)
        app_pids = {pid for pid in app_pids if pid not in nodes or not nodes[pid]["exited"]}
        self.monitor_context.update(total_rss_bytes=rss, application_pids=sorted(app_pids))
        self._rss_peak(job, state, rss)
        if rss > self.rules["aggregate_cpu_tree_rss_bytes"]:
            raise Violation("Aggregate process-tree RSS hard limit (includes native late children)")
        phase = self._phases(job)[-1]["name"]
        roots = {job["owner_pid"]: ("launcher", job["owner_start"]),
            job["pid"]: ("worker", job["process_start"]), job["watchdog_pid"]: ("guardian", job["watchdog_start"])}
        for pid, (role, start) in roots.items():
            record = records.get(pid)
            if role == "worker" and record is None and self._worker_finished(job, state):
                return rss
            if record is None or record["process_start"] != start:
                raise Violation("Missing exact live " + role + " identity")
            name, pin = self._pin(record["exe"], record["cmdline"], role, job, phase, record["exe_stat"])
            record.update(classification=role, tool=name, exe_sha256_preflight=pin["sha256"])
            if role == "worker":
                if record["token"] != job["id"] or record["ppid"] != job["owner_pid"] or record["pgid"] != pid or record["sid"] != pid:
                    raise Violation("Worker ancestry/session/token differs")
            elif record["token"] is not None:
                raise Violation("Control-plane process must not carry application token")
            if role == "guardian" and (record["ppid"] != job["owner_pid"] or record["pgid"] != pid or record["sid"] != pid):
                raise Violation("Guardian ancestry/session differs")
        tracer_record = records.get(tracer.pid)
        tracer_pin = next(p for p in self.process_policy["tools"].values() if p["role"] == "tracer")
        if (tracer_record is None or tracer_record["process_start"] != state["tracer_start"]
                or tracer_record["ppid"] != guardian.pid or tracer_record["pgid"] != records[guardian.pid]["pgid"]
                or tracer_record["sid"] != records[guardian.pid]["sid"] or tracer_record["token"] is not None
                or tracer_record["exe"] != tracer_pin["path"] or tracer_record["exe_stat"] != tracer_pin["stat"]
                or tracer_record["cmdline"] != tracer.args):
            raise Violation("Unknown tracer identity/executable/argv/ownership")
        tracer_record.update(classification="tracer", exe_sha256_preflight=tracer_pin["sha256"])
        allowed = set(roots) | {tracer.pid}
        if query is not None:
            process, start, deadline, executable = query
            record = records.get(process.pid)
            if record is not None:
                if (record["process_start"] != start or record["ppid"] != guardian.pid or record["token"] is not None
                        or record["pgid"] != records[guardian.pid]["pgid"] or record["sid"] != records[guardian.pid]["sid"]
                        or record["exe"] != str(executable) or record["cmdline"] != process.args or time.monotonic() > deadline):
                    raise Violation("Owned graphics query identity/argv/deadline differs")
                name, pin = self._pin(record["exe"], record["cmdline"], "query", job, phase, record["exe_stat"])
                if Path(pin["path"]).name != "nvidia-smi":
                    raise Violation("Only exact owned nvidia-smi query is control-plane support")
                record.update(classification="query", tool=name, exe_sha256_preflight=pin["sha256"])
                self._query_update(job, state, query, record)
                allowed.add(process.pid)
            else:
                # Only the exact owned Popen+start+command may resolve a proc exit
                # race. No other disappearing helper receives this exemption.
                name, pin = self._pin(str(executable), process.args, "query", job, phase)
                if Path(pin["path"]).name != "nvidia-smi" or time.monotonic() > deadline:
                    raise Violation("Unknown completed graphics query identity/deadline")
                try:
                    process.wait(timeout=max(0., deadline - time.monotonic()))
                except subprocess.TimeoutExpired as exc:
                    raise Violation("Living query identity unavailable before deadline") from exc
                self._query_update(job, state, query, dict(pid=process.pid, process_start=start,
                    ppid=guardian.pid, exe=str(executable), exe_stat=pin["stat"], exe_sha256_preflight=pin["sha256"],
                    cmdline=process.args, classification="query", tool=name, rss_bytes=None,
                    rss_status="not_sampled", identity_status="exact_owned_query_completed_during_proc_read"))
                allowed.add(process.pid)
        if len(app_pids) > 2:
            raise Violation("Application process cap exceeds max_application_processes=2")
        for pid, record in records.items():
            if pid in allowed:
                continue
            node = nodes.get(pid)
            if node is not None and node.get("terminal_verified"):
                for observed in observations.get(pid, []):
                    self._observation_epoch(job, node, observed, nodes)
                continue
            record["classification"] = node["classification"] if node else "unidentified"
            if (node is None or node["thread"] or node["classification"] not in SERIAL or not node["execs"]
                    or pid not in app_pids and not node["exited"] or record["token"] != job["id"] or record["ppid"] != nodes[node["parent"]]["tgid"]):
                raise Violation("Unknown helper identity/ancestry; no helper exemptions")
            if not self._observation_epoch(job, node, record, nodes):
                raise Violation("Native exec/live executable or argv differs")
            for observed in observations.get(pid, []):
                self._observation_epoch(job, node, observed, nodes)
            name, pin = self._pin(record["exe"], record["cmdline"], node["classification"], job, node["phase"], record["exe_stat"])
            record.update(tool=name, exe_sha256_preflight=pin["sha256"], native_birth_wall=node["birth_wall"], ancestry_pid=node["parent"])
        for pid, node in nodes.items():
            if not node["thread"] and pid != job["pid"] and not node.get("terminal_verified"):
                if pid not in records or not self._observation_epoch(job, node, records[pid], nodes):
                    raise Violation("Native child identity incomplete: require fresh live proof or complete pinned native lifetime")
        if any(pid not in allowed and pid not in nodes for pid in missing):
            raise Violation("Unknown vanished helper identity")
        now = clock()
        if any(not 0 <= now - record["last_observed_clock"] <= self.process_policy["freshness_s"]
                for pid, record in records.items() if record["classification"] != "query"
                and not nodes.get(pid, {}).get("terminal_verified")):
            raise Violation("Stale live process/RSS proof at completed sample")
        self.monitor_context["native_resource_coverage"] = state.get("native_resource_coverage", {})
        self._snapshot(job, state, records, rss)
        state["usage_clock"] = now
        return rss

    def supervision_sample(self, job):
        """Called only after successful usage AND graphics, never from a timer."""
        state = self._state(job)
        if state.get("worker_finished"):
            return False
        if (job.get("watchdog_pid") != os.getpid() or state.get("usage_clock") is None
                or job.get("watchdog_start") != stage.base.process_start(os.getpid())
                or state.get("sampled_usage_clock") == state["usage_clock"]
                or clock() - state["usage_clock"] > self.process_policy["freshness_s"]):
            raise Violation("Completed process monitor sample proof missing")
        if not self.rules.get("unit_test_only"):
            graphics = getattr(self, "_graphics_sample", None)
            if not graphics or graphics["job"] != job["id"] or clock() - graphics["at_clock"] > 3:
                raise Violation("Completed total-device graphics proof missing")
        state["sequence"] += 1
        lease = dict(schema=VERSION, job=job["id"], clock=clock(), sequence=state["sequence"],
            watchdog_pid=os.getpid(), watchdog_start=stage.base.process_start(os.getpid()),
            pid=job["pid"], process_start=job["process_start"], owner_pid=job["owner_pid"], owner_start=job["owner_start"])
        _write(self._output(job) / "completed-sample.json", lease, maximum=4096)
        state.update(completed=True, sampled_usage_clock=state["usage_clock"])
        return True

    def supervision_check(self, job):
        """Cheap, ledger-free independent liveness check in launcher AND worker."""
        now = clock()
        old = self._lease_cache.get(job["id"])
        cached = old is not None and 0 <= now - old[0] < .05
        if cached:
            lease = old[1]
        else:
            try:
                lease = _lease_json(self._output(job) / "completed-sample.json")
            except FileNotFoundError:
                now = clock()
                if old is None and 0 <= now - job.get("started_clock", job.get("launch_intent_clock", -math.inf)) <= self.process_policy["startup_s"]:
                    return
                raise Violation("Completed monitor lease missing after startup")
            if old and (lease["sequence"] < old[1]["sequence"] or lease["clock"] < old[1]["clock"] or lease["sequence"] == old[1]["sequence"] and lease != old[1]):
                raise Violation("Completed monitor lease replay/regression")
        now = clock()  # Renewal can occur while opening/reading the old inode.
        if (lease.get("schema") != VERSION or lease.get("job") != job["id"]
                or type(lease.get("sequence")) is not int or lease["sequence"] <= 0
                or type(lease.get("clock")) not in (float, int) or not math.isfinite(lease["clock"])
                or not 0 <= now - lease["clock"] <= self.process_policy["freshness_s"]):
            raise Violation("Stale/invalid completed monitor sample; living stalled guardian is insufficient")
        expected = self._known.get(job["id"], {}) | job
        for key in ("pid", "process_start", "owner_pid", "owner_start", "watchdog_pid", "watchdog_start"):
            if key in expected and lease.get(key) != expected[key]:
                raise Violation("Completed monitor lease identity mismatch")
        caller = os.getpid()
        if caller not in (lease["pid"], lease["owner_pid"]):
            raise Violation("Completed monitor lease caller is neither owned launcher nor worker")
        expected_start = lease["process_start"] if caller == lease["pid"] else lease["owner_start"]
        if stage.base.process_start(caller) != expected_start:
            raise Violation("Completed monitor lease caller PID identity changed")
        if not stage.base.alive(lease["watchdog_pid"], lease["watchdog_start"]):
            raise Violation("Completed monitor guardian identity is not live")
        if not 0 <= clock() - lease["clock"] <= self.process_policy["freshness_s"]:
            raise Violation("Stale completed monitor sample after identity checks")
        if not cached:
            self._lease_cache[job["id"]] = (now, lease)

    def cleanup(self, job):
        # No policy hashing, telemetry reads, or ledger work before stopping.
        error = termination_error = None
        termination_verified = policy_verified = False
        try:
            termination_verified = bool(super().cleanup(job))
        except Exception as exc:
            termination_error = str(exc)
        try:
            state = self._state(job)
            state.update(final_trace_read_complete=False, final_native_reconciled=False, native_causal_error=None)
            if state.get("query_current"):
                self._query_update(job, state, None, flush=True)
            tracer = state.get("tracer")
            if tracer is not None:
                if tracer.poll() is None:
                    tracer.terminate()
                    try:
                        tracer.wait(timeout=.2)
                    except subprocess.TimeoutExpired:
                        tracer.kill()
                        tracer.wait(timeout=.2)
                self._native(job, final=True)
            elif any(p.name.startswith("process-trace.") for p in self._output(job).iterdir()):
                # Launcher records late native execs even after killing guardian.
                proof = _json(self._output(job) / "trace-permission.json", 4096)
                if (proof.get("schema") != VERSION or proof.get("job") != job["id"] or any(proof.get(k) != job[k] for k in
                        ("pid", "process_start", "owner_pid", "owner_start", "watchdog_pid", "watchdog_start"))):
                    raise Violation("Final native trace permission identity differs")
                snapshot_path = self._output(job) / "process-snapshot.json"
                if os.path.lexists(snapshot_path):
                    snapshot = _json(snapshot_path)
                    if (snapshot.get("schema") != VERSION or snapshot.get("job") != job["id"]
                            or snapshot.get("watchdog_pid") != job["watchdog_pid"] or snapshot.get("watchdog_start") != job["watchdog_start"]
                            or not isinstance(snapshot.get("records"), list)
                            or len(snapshot["records"]) > BOUNDS["active_records"]):
                        raise Violation("Final guardian snapshot identity differs")
                    validated = {}
                    for record in snapshot["records"]:
                        if (not isinstance(record, dict) or type(record.get("pid")) is not int or record["pid"] <= 0
                                or record["pid"] in validated or type(record.get("process_start")) not in (int, float)
                                or not math.isfinite(record["process_start"]) or record["process_start"] < 0
                                or record.get("classification") not in ROLES | {"unidentified"}
                                or not isinstance(record.get("exe"), str) or not isinstance(record.get("cmdline"), list)
                                or not record["cmdline"] or any(not isinstance(a, str) for a in record["cmdline"])
                                or not isinstance(record.get("exe_stat"), dict)):
                            raise Violation("Duplicate/malformed final process identity record")
                        for role, pid_key, start_key in (("worker", "pid", "process_start"),
                                ("launcher", "owner_pid", "owner_start"), ("guardian", "watchdog_pid", "watchdog_start")):
                            if record["pid"] == job[pid_key] and (record["process_start"] != job[start_key] or record["classification"] != role):
                                raise Violation("Final root process identity differs")
                        validated[record["pid"]] = record
                    state["records"] = validated
                state["trace"] = NativeTrace(self._output(job), job["pid"])
                self._native(job, final=True)
            elif job.get("pid"):
                raise Violation("Native trace missing for a started worker")
            if any(not n["thread"] and (n["identity_status"] not in {"proc_verified", "native_lifetime_verified"} or
                    n["pid"] != job["pid"] and n["classification"] not in SERIAL) for n in state.get("nodes", {}).values()):
                raise Violation("Final native process identity remains unverified")
            policy_verified = True
        except Exception as exc:
            error = str(exc)
        try:
            state = self._state(job)
            ended = clock()
            nodes = state.get("nodes", {})
            root = nodes.get(job.get("pid"), {})
            captured_termination = (not job.get("pid") or bool(state.get("final_trace_read_complete")
                and state.get("final_native_reconciled") and not state.get("native_causal_error")
                and (root.get("exited") or "exit_entry_wall" in root and not stage.base.alive(job["pid"], job["process_start"]))
                and all(node.get("exited") for pid, node in nodes.items() if pid != job["pid"] and not node["thread"])))
            residual_unknown = not (termination_verified and captured_termination)
            if policy_verified and not captured_termination:
                policy_verified = False
                error = "Final native capture/termination evidence is incomplete"
            peak_error = None
            if job.get("pid"):
                try:
                    peak = _json(self._output(job) / "process-rss-peak.json", 4096)
                    value = peak.get("peak_sampled_tree_rss_bytes")
                    if (peak.get("schema") != VERSION or peak.get("job") != job["id"]
                            or any(peak.get(key) != job[key] for key in ("pid", "process_start", "watchdog_pid", "watchdog_start"))
                            or type(value) is not int or value < 0 or type(peak.get("clock")) not in (int, float)
                            or not math.isfinite(peak["clock"]) or peak["clock"] > ended):
                        raise Violation("Final cumulative sampled RSS identity/value differs")
                    state["peak_sampled_tree_rss_bytes"] = max(state.get("peak_sampled_tree_rss_bytes", 0), value)
                except Exception as exc:
                    peak_error = str(exc)
            clean = bool(termination_verified and policy_verified and not residual_unknown and peak_error is None)
            for record in [*state["records"].values(), *state.get("recent_records", [])]:
                if not stage.base.alive(record["pid"], record["process_start"]):
                    record["exit_clock_bounds"] = [record["last_observed_clock"], ended]
                    record["exit_status"] = "not_live_at_verified_cleanup"
            final = dict(schema=VERSION, kind="cleanup", job=job["id"], observer_pid=os.getpid(),
                clock=ended, verified=clean, error=error or termination_error or peak_error,
                termination=dict(inherited_verified=termination_verified, inherited_error=termination_error,
                    captured_tree_verified=bool(termination_verified and captured_termination),
                    scope="Observed owned tree only; not executable compliance or proof of uncaptured descendants"),
                policy_trace=dict(verified=policy_verified, error=error, causal_error=state.get("native_causal_error")),
                residual_unknown=residual_unknown, peak_sampled_tree_rss_bytes=state.get("peak_sampled_tree_rss_bytes"),
                sampled_rss_error=peak_error,
                sampled_rss_scope="Cumulative sampled maximum, not a continuous or unsampled-child upper bound",
                records=list(state["records"].values()) + list(state.get("recent_records", [])),
                native_nodes=list(state.get("nodes", {}).values())[-BOUNDS["recent"]:],
                native_resource_coverage=state.get("native_resource_coverage", {}),
                history="process-history.jsonl and process-trace.* retain complete bounded evidence",
                query_completed=state.get("query_count", 0), query_recent=list(state.get("query_recent", [])))
            path = self._output(job) / ("process-cleanup-" + str(os.getpid()) + ".json")
            if not os.path.lexists(path):
                _write(path, final, exclusive=True)
        except Exception:
            clean = False
        return clean
