"""RAM-only mandatory guardian (G), optional diagnostics (D), launcher (P) API.

P creates Channels, passes only readonly_fd() capabilities to readers, and closes
unused inherited writers. Channel(fd) owns a newly reopened RO descriptor;
Channel(fd, writable=True) owns a duplicate of the sole writer. Close explicitly.
Job/control identity uses id, nonce, authorization_id, boot_id, pid/process_start
(worker), owner_pid/owner_start. Control schema is research_control_v2, with
state GATED/RUN/STOP, owner_tick_ns, deadline_ns, diag_pid/diag_start (0 until
registered), and pre-cleanup active_exit_ns on STOP. Job has the same absolute
CLOCK_BOOTTIME deadline_ns. Rules/job are
validated copies in RAM, not paths. P must independently enforce validate_sample
freshness, cache every observed owned identity, and warn, NOT stop W, on stale D.
stop_owned returns (verified: bool, summary: dict), excludes P/G/D, writes nothing.
run_sampler returns an event or None; P archives it, then stops D after W.
CLI: python -m scripts.research_safety sampler|diagnostics --sample-fd N
--control-fd N --job-json JSON --rules-json JSON [--progress-fd N --event-fd N].
Caller redirects G stdout/stderr to DEVNULL; never give W a control/sample writer.
"""
import argparse
import copy
import ctypes
import fcntl
import json
import math
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import time

import psutil  # Preload the pure memory helper's dependency before entering G.

from scripts import research_monitor as monitor
from scripts.long_stage2_campaign import memory_snapshot

GIB = 1024**3
LEASE_NS = 12_000_000_000
# Linux ABI: the project's standalone Python omits these wrappers/constants.
F_ADD_SEALS, F_GET_SEALS, SIZE_SEALS = 1033, 1034, 0x02 | 0x04
IDENTITY = ("id", "nonce", "authorization_id", "boot_id", "pid", "process_start", "owner_pid", "owner_start")


def clock_ns():
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME)


class BusyError(RuntimeError):
    """A kernel lock stayed busy for the bounded retry window."""


class ChannelOverflowError(ValueError):
    """Telemetry is incomplete, not a process-count permission violation."""


def gpu_uuid_key(value):
    if not isinstance(value, str) or re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", value) is None:
        raise ValueError("Require a full physical GPU UUID")
    return "GPU-" + value[4:].lower()


class SharedExecutionLock:
    """Cross-worktree Track A/B API, acquired OUTSIDE the active safety loop.

    acquire(uuid) takes nonblocking flock on /tmp/macro2-execution-GPU-UUID.lock.
    Every track must use this exact API/path, including for CPU Native/rendering
    if sharing exclusive execution. Never unlink the file or use worktree locks.
    Pass fd to W/G (not arbitrary helpers); release(containment_verified=True)
    ONLY after verified owned containment. There is intentionally no destructor
    or context-manager unlock. Inherited G keeps the lock after launcher death.
    This is advisory, not a security boundary against hostile same-UID writers.
    """
    @classmethod
    def acquire(cls, gpu_uuid):
        parent = Path("/tmp")
        info = parent.lstat()
        if (parent != parent.resolve() or not stat.S_ISDIR(info.st_mode) or info.st_uid != 0
                or not info.st_mode & stat.S_ISVTX):
            raise ValueError("Require canonical root-owned sticky /tmp")
        lock = cls()
        lock.path = parent / ("macro2-execution-" + gpu_uuid_key(gpu_uuid) + ".lock")
        lock.fd = os.open(lock.path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK, 0o600)
        try:
            lock._check()
            try:
                fcntl.flock(lock.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise BusyError("GPU execution is already owned by another track/job") from None
            lock._check()
            return lock
        except BaseException:
            os.close(lock.fd)
            lock.fd = -1
            raise

    def _check(self):
        opened, named = os.fstat(self.fd), self.path.lstat()
        if (not stat.S_ISREG(opened.st_mode) or opened.st_uid != os.getuid() or opened.st_nlink != 1
                or stat.S_IMODE(opened.st_mode) != 0o600
                or (opened.st_dev, opened.st_ino) != (named.st_dev, named.st_ino)
                or not stat.S_ISREG(named.st_mode)):
            raise ValueError("Unsafe/replaced shared GPU lock inode or permissions")

    def release(self, *, containment_verified):
        if containment_verified is not True:
            raise RuntimeError("Keep execution lock until containment is verified")
        self._check()
        os.close(self.fd)  # Inherited holders must also have exited; never unlink.
        self.fd = -1


def compute_query_args(gpu_uuid):
    return ["/usr/bin/nvidia-smi", "--id=" + gpu_uuid_key(gpu_uuid),
            "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader,nounits"]


def parse_compute_processes(stdout, gpu_uuid):
    """Strict total-device compute enumeration; exited PID races are not owners."""
    expected, records = gpu_uuid_key(gpu_uuid), []
    for line in stdout.splitlines():
        pid, uuid = [part.strip() for part in line.split(",")]
        if not pid.isdecimal() or int(pid) <= 0 or gpu_uuid_key(uuid) != expected:
            raise ValueError("Incomplete/wrong-device GPU compute census")
        pid = int(pid)
        try:
            start = monitor.process_start(pid)
        except (FileNotFoundError, ProcessLookupError):
            continue
        if not monitor.identity_gone(pid, start):
            records.append(dict(pid=pid, process_start=start))
    return records


def idle_gpu(gpu_uuid):
    """Prelaunch refusal, not a workload. Caller already holds shared lock."""
    query = subprocess.run(compute_query_args(gpu_uuid), capture_output=True, text=True, check=True, timeout=2)
    if parse_compute_processes(query.stdout, gpu_uuid):
        raise BusyError("Live GPU compute exists outside the new job")


def readonly_fd(fd):
    return os.open(f"/proc/self/fd/{fd}", os.O_RDONLY | os.O_CLOEXEC)


def fd_capabilities(fd):
    mode = fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE
    return dict(readable=mode != os.O_WRONLY, writable=mode != os.O_RDONLY,
                size=os.fstat(fd).st_size, seals=fcntl.fcntl(fd, F_GET_SEALS))


class Channel:
    def __init__(self, fd, *, writable=False):
        caps = fd_capabilities(fd)
        if not caps["readable"] or (writable and not caps["writable"]):
            raise ValueError("Wrong channel capability")
        if caps["size"] < 8 or caps["seals"] & SIZE_SEALS != SIZE_SEALS:
            raise ValueError("Expected a size-sealed memfd")
        self.fd = os.dup(fd) if writable else readonly_fd(fd)
        self.writable, self.size = writable, caps["size"]
        self._reader = readonly_fd(fd) if writable else self.fd

    @classmethod
    def create(cls, size=1024**2):
        if type(size) is not int or size < 8:
            raise ValueError("Invalid channel size")
        libc = ctypes.CDLL(None, use_errno=True)
        libc.memfd_create.argtypes = [ctypes.c_char_p, ctypes.c_uint]
        fd = libc.memfd_create(b"research-channel", 0x01 | 0x02)  # CLOEXEC | ALLOW_SEALING
        if fd < 0:
            raise OSError(ctypes.get_errno(), "memfd_create failed")
        try:
            os.ftruncate(fd, size)
            if os.pwrite(fd, bytes(size), 0) != size:  # Allocate/prefault before admitting work.
                raise OSError("Short memfd prefault")
            fcntl.fcntl(fd, F_ADD_SEALS, SIZE_SEALS | 0x01)
            return cls(fd, writable=True)
        finally:
            os.close(fd)

    def readonly_fd(self):
        return readonly_fd(self.fd)

    def close(self):
        if self.fd >= 0:
            if self._reader != self.fd:
                os.close(self._reader)
            os.close(self.fd)
            self.fd = -1

    @staticmethod
    def _lock(fd, mode):
        for attempt in range(3):
            try:
                fcntl.flock(fd, mode | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                if attempt == 2:
                    raise BusyError("Channel lock busy") from None
                time.sleep(.001)

    def write(self, value):
        if not self.writable:
            raise PermissionError("Read-only channel")
        payload = json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode("ascii")
        data = len(payload).to_bytes(8, "big") + payload
        if len(data) > self.size:
            raise ChannelOverflowError("Incomplete telemetry: memfd capacity exceeded")
        self._lock(self.fd, fcntl.LOCK_EX)
        try:
            if os.pwrite(self.fd, data, 0) != len(data):
                raise OSError("Short channel write")
        finally:
            fcntl.flock(self.fd, fcntl.LOCK_UN)

    def read(self):
        self._lock(self._reader, fcntl.LOCK_SH)
        try:
            length = int.from_bytes(os.pread(self._reader, 8, 0), "big")
            if not 0 < length <= self.size - 8:
                raise ValueError("Empty or invalid channel header")
            payload = os.pread(self._reader, length, 8)
            if len(payload) != length:
                raise ValueError("Short channel payload")
        finally:
            fcntl.flock(self._reader, fcntl.LOCK_UN)
        return json.loads(payload)


def _identity(job):
    return {k: job[k] for k in IDENTITY}


def _validate(job, rules):
    schema_valid = rules.get("schema") == "research_local_v2" or (
        rules.get("schema") == "research_local_v3" and rules.get("authorization_id") == "macro2-research-mode-v3")
    if (not all(isinstance(job[k], str) and job[k] for k in IDENTITY[:4])
            or job["authorization_id"] != rules["authorization_id"] or not schema_valid
            or job["boot_id"] != Path("/proc/sys/kernel/random/boot_id").read_text().strip()):
        raise ValueError("Invalid RAM authority/boot binding")
    for pid, start in (("pid", "process_start"), ("owner_pid", "owner_start")):
        if type(job[pid]) is not int or job[pid] <= 0 or not math.isfinite(job[start]) or job[start] <= 0:
            raise ValueError("Invalid process identity")
    if type(job["deadline_ns"]) is not int or job["deadline_ns"] <= 0:
        raise ValueError("Require absolute boottime runtime deadline")
    if job["pid"] == job["owner_pid"]:
        raise ValueError("Worker and owner must be distinct")


def validate_sample(record, job, *, now_ns=None, after_sequence=0):
    """Return validity, without stamping/replaying a read as a new observation.

    after_sequence is the last ACCEPTED good_sequence, not the last loop tick.
    P retains the accepted begin timestamp across BusyError/incomplete records.
    """
    now = clock_ns() if now_ns is None else now_ns
    try:
        return (record["schema"] == "research_sample_v2" and all(record[k] == job[k] for k in IDENTITY)
                and all(record[k] == job[k] for k in ("guardian_pid", "guardian_start") if k in job)
                and record["mandatory_valid"] is True and record["census_complete"] is True
                and type(record["good_sequence"]) is int and record["good_sequence"] > after_sequence
                and all(type(record[k]) is int for k in ("sample_begin_ns", "sample_end_ns", "publish_ns"))
                and record["last_good_sample_begin_ns"] == record["sample_begin_ns"]
                and 0 < record["sample_begin_ns"] <= record["sample_end_ns"] <= record["publish_ns"] <= now
                and now - record["sample_begin_ns"] < LEASE_NS and not record.get("unsafe_resources"))
    except (KeyError, TypeError, ValueError):
        return False


def _census(record, tree, job):
    if (any(tree[k] != job[k] for k in ("id", "pid", "process_start", "boot_id"))
            or type(tree["rss_bytes"]) not in (int, float) or not math.isfinite(tree["rss_bytes"])
            or tree["rss_bytes"] < 0 or not math.isfinite(tree["cpu_s"]) or tree["cpu_s"] < 0):
        raise ValueError("Invalid mandatory process census")
    records = {(r["pid"], r["process_start"]): {k: r[k] for k in ("pid", "process_start", "role")}
               for r in tree["processes"]}
    for cache, role in (("_known", "member"), ("_aux", "aux")):
        for pid, start in job.get(cache, {}).items():
            records.setdefault((int(pid), start), dict(pid=int(pid), process_start=start, role=role))
    record.update(owned=list(records.values()), census_complete=tree["ownership_complete"] is True,
                  rss_bytes=tree["rss_bytes"], cpu_s=tree["cpu_s"])


def query_gpu(job):
    """Absolute driver executable, cached args, <=2s query + <=.2s reap."""
    if "_gpu_args" not in job:
        fields = "memory.used,memory.total,memory.free,temperature.gpu,ecc.errors.uncorrected.volatile.total,ecc.errors.uncorrected.aggregate.total"
        job["_gpu_args"] = ["/usr/bin/nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits"]
        if job.get("_gpu_uuid"):
            job["_gpu_args"].append("--id=" + job["_gpu_uuid"])
    deadline = clock_ns() + 2_000_000_000
    query = subprocess.Popen(job["_gpu_args"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             text=True, start_new_session=True)
    try:
        job.setdefault("_aux", {})[str(query.pid)] = monitor.process_start(query.pid)
        tree = monitor.snapshot(job, metadata=False)
        if job.get("_discovery"):
            job["_discovery"](tree)
        if tree["rss_bytes"] > 8 * GIB:
            return dict(devices=[], tree=tree)
        stdout, _ = query.communicate(timeout=max(.001, (deadline - clock_ns()) / 1e9))
        if query.returncode or clock_ns() > deadline:
            raise RuntimeError("Failed/late nvidia-smi query")
        devices = []
        for line in stdout.splitlines():
            used, total, free, temp, *ecc = [v.strip() for v in line.split(",")]
            devices.append(dict(used_bytes=int(used) * 1024**2, total_bytes=int(total) * 1024**2,
                free_bytes=int(free) * 1024**2, temperature_c=float(temp),
                ecc_uncorrected=[None if v in ("N/A", "[N/A]", "Not Supported", "[Not Supported]") else int(v) for v in ecc]))
        return dict(devices=devices, tree=tree)
    finally:
        if query.poll() is None:
            query.kill()
        try:
            query.wait(timeout=.2)
        finally:
            query.stdout.close()


def query_gpu_compute(job):
    """Mandatory V3 exclusivity check, with the live query included in RAM."""
    deadline = clock_ns() + 2_000_000_000
    query = subprocess.Popen(compute_query_args(job["_gpu_uuid"]), stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, text=True, start_new_session=True)
    try:
        job.setdefault("_aux", {})[str(query.pid)] = monitor.process_start(query.pid)
        tree = monitor.snapshot(job, metadata=False)
        if job.get("_discovery"):
            job["_discovery"](tree)
        if tree["rss_bytes"] > 8 * GIB:
            return dict(processes=[], tree=tree)
        stdout, _ = query.communicate(timeout=max(.001, (deadline-clock_ns())/1e9))
        if query.returncode or clock_ns() > deadline:
            raise RuntimeError("Failed/late GPU compute census")
        processes = parse_compute_processes(stdout, job["_gpu_uuid"])
        # Own helpers can start while the query runs; classify against a fresh
        # numeric census, retaining the query's earlier live-RSS bracket.
        after = monitor.snapshot(job, metadata=False)
        after["rss_bytes"] = max(tree["rss_bytes"], after["rss_bytes"])
        after["ownership_complete"] &= tree["ownership_complete"]
        if job.get("_discovery"):
            job["_discovery"](after)
        return dict(processes=processes, tree=after)
    finally:
        if query.poll() is None:
            query.kill()
        try:
            query.wait(timeout=.2)
        finally:
            query.stdout.close()


def sample(job, rules, gpu_query=None):
    """One mandatory observation. Failure/loop ticks NEVER renew last-good time.

    Mutable job retains good_sequence, last-good begin, failure count and owned
    PID/start caches. publish_ns=0 until actual RAM publication by G.
    gpu_query(job)->{devices, tree?} is the CPU-test seam.
    Optional metadata/provenance, NVML, trace and normal files are NOT required.
    """
    begin = clock_ns()
    record = dict(_identity(job), schema="research_sample_v2", sample_begin_ns=begin, publish_ns=0,
        guardian_pid=job.get("guardian_pid"), guardian_start=job.get("guardian_start"),
        diag_pid=job.get("diag_pid", 0), diag_start=job.get("diag_start", 0),
        good_sequence=job.get("_good_sequence", 0), last_good_sample_begin_ns=job.get("_last_good_ns", 0),
        mandatory_valid=False, census_complete=False, owned=[], phase="cpu", phase_evidence=[], unsafe_resources=False)

    def phase(name):
        now = clock_ns()
        if record["phase_evidence"]:
            record["phase_evidence"][-1]["end_ns"] = now
        record["phase"] = name
        record["phase_evidence"].append(dict(phase=name, begin_ns=now))
        if job.get("_phase"):
            job["_phase"](record)

    try:
        if job["authorization_id"] != rules["authorization_id"]:
            raise ValueError("Authority mismatch")
        phase("cpu")
        tree = monitor.snapshot(job, metadata=False)
        _census(record, tree, job)
        phase("memory")
        memory = memory_snapshot()
        record["memory"] = memory
        if tree["rss_bytes"] > 8 * GIB or memory["available_bytes"] < 8 * GIB:
            record["unsafe_resources"] = True
            return record
        phase("gpu")
        if job.get("_discovery"):
            job["_discovery"](tree)
        job["_gpu_uuid"] = rules.get("gpu_monitor", {}).get("gpu_uuid")
        gpu = (gpu_query or query_gpu)(job)
        during = gpu.pop("tree", tree)
        _census(record, during, job)
        record["rss_bytes"] = max(tree["rss_bytes"], during["rss_bytes"])
        record["unsafe_resources"] = record["rss_bytes"] > 8 * GIB
        record["census_complete"] &= tree["ownership_complete"]
        record["gpu"] = gpu
        for d in gpu["devices"]:
            values = [d[k] for k in ("used_bytes", "total_bytes", "free_bytes", "temperature_c")]
            if (record["rss_bytes"] > 8 * GIB or d["used_bytes"] > 5 * GIB or d["free_bytes"] < GIB
                    or d["temperature_c"] >= 83 or any(v is not None and v > 0 for v in d["ecc_uncorrected"])):
                record["unsafe_resources"] = True
            if (not all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in values)
                    or d["total_bytes"] <= 0 or d["used_bytes"] + d["free_bytes"] > d["total_bytes"]
                    or len(d["ecc_uncorrected"]) != 2
                    or any(v is not None and (type(v) is not int or v < 0) for v in d["ecc_uncorrected"])):
                raise ValueError("Incomplete device sample")
        if record["unsafe_resources"]:
            return record  # Never delay a known unsafe state for another query.
        if rules.get("exclusive_gpu_compute") is True:
            phase("gpu_compute")
            compute = query_gpu_compute(job)
            _census(record, compute["tree"], job)
            record["census_complete"] &= tree["ownership_complete"] and during["ownership_complete"]
            record["rss_bytes"] = max(tree["rss_bytes"], during["rss_bytes"], compute["tree"]["rss_bytes"])
            identities = {(r["pid"], r["process_start"]) for r in compute["tree"]["processes"] if r["role"] == "member"}
            gpu["compute_processes"] = compute["processes"]
            gpu["foreign_compute"] = [r for r in compute["processes"] if (r["pid"], r["process_start"]) not in identities
                                      and not monitor.identity_gone(r["pid"], r["process_start"])]
            record["unsafe_resources"] = bool(gpu["foreign_compute"]) or record["rss_bytes"] > 8 * GIB
        if (any(record[k] != job[k] for k in IDENTITY) or not record["census_complete"]
                or not gpu["devices"] or not math.isfinite(record["rss_bytes"])
                or record["rss_bytes"] < 0 or not math.isfinite(memory["available_bytes"]) or clock_ns() - begin >= LEASE_NS):
            raise ValueError("Incomplete/late mandatory observation")
        if not record["unsafe_resources"]:
            peaks = job.setdefault("_peaks", dict(samples=0, rss_bytes=0, device_used_bytes=0,
                temperature_c=0, minimum_available_bytes=memory["available_bytes"]))
            peaks.update(samples=peaks["samples"] + 1, rss_bytes=max(peaks["rss_bytes"], record["rss_bytes"]),
                device_used_bytes=max(peaks["device_used_bytes"], *(d["used_bytes"] for d in gpu["devices"])),
                temperature_c=max(peaks["temperature_c"], *(d["temperature_c"] for d in gpu["devices"])),
                minimum_available_bytes=min(peaks["minimum_available_bytes"], memory["available_bytes"]))
            record["peaks"] = dict(peaks)
            phase("complete")
            job["_good_sequence"] = record["good_sequence"] = record["good_sequence"] + 1
            job["_last_good_ns"] = record["last_good_sample_begin_ns"] = begin
            job["_failures"] = 0
            record["mandatory_valid"] = True
    except Exception as exc:
        record.update(failure=type(exc).__name__ + ": " + str(exc), telemetry_overflow=isinstance(exc, ChannelOverflowError))
    finally:
        if not record["mandatory_valid"]:
            job["_failures"] = job.get("_failures", 0) + 1
        # A failed driver query must not overwrite its earlier ownership discovery.
        owned = {(r["pid"], r["process_start"]): r for r in record["owned"]}
        for cache, role in (("_known", "member"), ("_aux", "aux")):
            for pid, start in job.get(cache, {}).items():
                owned.setdefault((int(pid), start), dict(pid=int(pid), process_start=start, role=role))
        record["owned"] = list(owned.values())
        end = clock_ns()
        if record["phase_evidence"]:
            record["phase_evidence"][-1]["end_ns"] = end
        record.update(sample_end_ns=end, failure_count=job.get("_failures", 0), loop_tick_ns=end)
    return record


def stop_owned(job, records, timeout_s=10):
    """Signal verified RAM identities FIRST, then census/retry. No resource file.

    P/G/D roots and this caller are excluded even if present in cached members.
    A false return is a containment failure, not a recoverable runtime deadline.
    """
    if job["boot_id"] != Path("/proc/sys/kernel/random/boot_id").read_text().strip():
        return False, dict(reason="Boot mismatch")
    protected = {os.getpid(), *(job[k] for k in ("owner_pid", "guardian_pid", "diag_pid") if job.get(k))}
    if job["pid"] in protected:
        return False, dict(reason="Worker overlaps a protected root")
    targets = {(job["pid"], job["process_start"])}
    targets.update((r["pid"], r["process_start"]) for r in records if r["role"] in ("member", "aux"))
    for r in records:
        if r["role"] in ("member", "aux") and r["pid"] not in protected:
            job.setdefault("_known" if r["role"] == "member" else "_aux", {})[str(r["pid"])] = r["process_start"]
    targets.update((int(p), s) for c in ("_known", "_aux") for p, s in job.get(c, {}).items())
    end, first, tree = clock_ns() + int(timeout_s * 1e9), True, {}
    try:
        while True:
            sig = signal.SIGTERM if first else signal.SIGKILL
            # Group identity is verified independently; never signal a protected group.
            try:
                if job["pid"] not in protected and monitor.alive(job["pid"], job["process_start"]):
                    group = os.getpgid(job["pid"])
                    protected_groups = set()
                    for pid in protected:
                        try:
                            protected_groups.add(os.getpgid(pid))
                        except ProcessLookupError:
                            pass
                    if (monitor.alive(job["pid"], job["process_start"]) and group == job["pid"]
                            and os.getsid(job["pid"]) == group and group not in protected_groups):
                        os.killpg(group, sig)
            except ProcessLookupError:
                pass
            for pid, start in targets:
                if pid not in protected:
                    monitor._signal(pid, start, sig)
            tree = monitor.snapshot(job, metadata=False)
            targets.update((r["pid"], r["process_start"]) for r in tree["processes"] if r["role"] in ("member", "aux"))
            live = [(p, s) for p, s in targets if p not in protected and not monitor.identity_gone(p, s)]
            if not live and tree["ownership_complete"]:
                return True, dict(verified=True, census=tree)
            if clock_ns() >= end:
                return False, dict(verified=False, surviving=live, census=tree)
            first = False
            time.sleep(.05)
    except (OSError, ValueError) as exc:
        return False, dict(verified=False, reason=str(exc), census=tree)


def _control(value, job):
    if (value["schema"] != "research_control_v2" or any(value[k] != job[k] for k in IDENTITY)
            or value["state"] not in ("GATED", "RUN", "STOP") or value["deadline_ns"] != job["deadline_ns"]
            or type(value["owner_tick_ns"]) is not int or not 0 < value["owner_tick_ns"] <= clock_ns()):
        raise ValueError("Invalid control identity/state/clock")
    if value["state"] == "STOP" and (type(value.get("active_exit_ns")) is not int
            or not 0 < value["active_exit_ns"] <= value["owner_tick_ns"]):
        raise ValueError("Invalid active-exit boundary")
    pid, start = value["diag_pid"], value["diag_start"]
    if type(pid) is not int or pid < 0 or (pid and (not math.isfinite(start) or start <= 0)):
        raise ValueError("Invalid diagnostic identity")
    if pid in (job["pid"], job["owner_pid"], job.get("guardian_pid")):
        raise ValueError("Diagnostic process overlaps a protected root")
    if pid:
        if job.get("diag_pid", pid) not in (0, pid) or job.get("diag_start", start) not in (0, start):
            raise ValueError("Diagnostic identity changed")
        job.update(diag_pid=pid, diag_start=start)
        job.setdefault("_aux", {})[str(pid)] = start
    return value


def run_sampler(sample_rw_fd, control_ro_fd, job, rules):
    for fd in (sample_rw_fd, control_ro_fd):
        os.set_inheritable(fd, False)
    job, rules = copy.deepcopy(job), copy.deepcopy(rules)
    allowed = sorted(os.sched_getaffinity(0))
    if len(allowed) > 5:
        os.sched_setaffinity(0, {allowed[-1]})
    _validate(job, rules)
    job.update(guardian_pid=os.getpid(), guardian_start=monitor.process_start(os.getpid()))
    output, control = Channel(sample_rw_fd, writable=True), Channel(control_ro_fd)
    started, command, last = clock_ns(), None, dict(_identity(job), schema="research_sample_v2",
        guardian_pid=job["guardian_pid"], guardian_start=job["guardian_start"], mandatory_valid=False,
        census_complete=False, owned=[], good_sequence=0, last_good_sample_begin_ns=0)
    last_good, admitted = started, False

    def publish(value):
        nonlocal last
        value = dict(value, publish_ns=clock_ns())
        output.write(value)
        last = value

    def discovery(tree):
        value = dict(last, mandatory_valid=False, phase=last.get("phase", "gpu"), loop_tick_ns=clock_ns(),
                     unsafe_resources=tree["rss_bytes"] > 8 * GIB)
        _census(value, tree, job)
        publish(value)

    def phase(value):
        pending = dict(last, **value) | dict(mandatory_valid=False, loop_tick_ns=clock_ns())
        owned = {(r["pid"], r["process_start"]): r for r in last.get("owned", [])}
        owned.update({(r["pid"], r["process_start"]): r for r in value["owned"]})
        pending["owned"] = list(owned.values())
        try:
            publish(pending)
        except BusyError:
            pass  # Phase evidence cannot renew or invalidate an observation.

    def finish(classification=None, hard=False, observation=None):
        records = (observation or last).get("owned", [])
        # Latch unsafe observations before potentially lengthy containment work.
        # The watchdog must not mistake an older safe frame for the last state.
        pending = dict(last if observation is None else observation, mandatory_valid=False, phase="stopping",
            event=None if classification is None else dict(_identity(job), **{"class": classification},
                hard=hard, at_ns=clock_ns(), reason=classification), cleanup_complete=False)
        try:
            publish(pending)
        except (BusyError, ChannelOverflowError):
            pass
        verified, summary = stop_owned(job, records)
        event = None if classification is None and verified else dict(_identity(job),
            **{"class": classification if verified else "supervision_lost"}, hard=hard or not verified,
            at_ns=clock_ns(), cleanup_complete=verified, reason=summary.get("reason", classification))
        terminal = dict(last if observation is None else observation, mandatory_valid=False, phase="stopped", event=event,
                        cleanup_complete=verified)
        try:
            publish(terminal)
        except ChannelOverflowError:
            try:
                publish(dict(_identity(job), schema="research_sample_v2", mandatory_valid=False, census_complete=False,
                    phase="telemetry_overflow", event=event, cleanup_complete=verified, telemetry_overflow=True,
                    owned=last["owned"], good_sequence=last["good_sequence"], last_good_sample_begin_ns=last["last_good_sample_begin_ns"]))
            except (BusyError, ChannelOverflowError):
                pass
        except BusyError:
            pass  # P independently detects stale publication and cleans its RAM census.
        return event

    def refresh():
        nonlocal command, admitted
        try:
            candidate = _control(control.read(), job)
            if command and candidate["owner_tick_ns"] < command["owner_tick_ns"]:
                raise ValueError("Control heartbeat replay")
            command = candidate
            admitted |= candidate["state"] == "RUN" or (
                type(candidate.get("verified_sample_sequence")) is int and candidate["verified_sample_sequence"] > 0)
        except BusyError:
            pass

    def expired(now):
        boundary = command["active_exit_ns"] if command and command["state"] == "STOP" else now
        return admitted and boundary-last_good >= LEASE_NS

    job["_discovery"] = discovery
    job["_phase"] = phase
    try:
        while True:
            try:
                refresh()
            except (ValueError, KeyError, TypeError):
                return finish("supervision_lost", True)
            now = clock_ns()
            if (expired(now) or command and command["state"] == "RUN" and now - command["owner_tick_ns"] >= LEASE_NS
                    or command is None and now - started >= LEASE_NS):
                return finish("supervision_lost", True)
            if not monitor.alive(job["owner_pid"], job["owner_start"]):
                return finish("recoverable_launcher_lost")
            if command and command["state"] == "STOP" or not monitor.alive(job["pid"], job["process_start"]):
                return finish()
            if now >= job["deadline_ns"]:
                return finish("recoverable_deadline")
            observation = sample(job, rules)
            if observation["unsafe_resources"] or observation.get("telemetry_overflow"):
                return finish("unsafe_resources" if observation["unsafe_resources"] else "supervision_lost", True, observation)
            try:
                refresh()  # P may have renewed while the driver query was in flight.
            except (ValueError, KeyError, TypeError):
                return finish("supervision_lost", True, observation)
            now = clock_ns()
            boundary = command["active_exit_ns"] if command and command["state"] == "STOP" else now
            # A query completing after STOP cannot retroactively renew the active lease.
            if observation["mandatory_valid"] and observation["sample_end_ns"] <= boundary:
                last_good = observation["sample_begin_ns"]
            if (expired(now)
                    or command and command["state"] == "RUN" and now-command["owner_tick_ns"] >= LEASE_NS):
                return finish("supervision_lost", True, observation)
            if not monitor.alive(job["owner_pid"], job["owner_start"]):
                return finish("recoverable_launcher_lost", observation=observation)
            if now >= job["deadline_ns"]:
                return finish("recoverable_deadline", observation=observation)
            if command and command["state"] == "STOP":
                return finish(observation=observation)
            if now-last_good >= LEASE_NS:
                gated = command is not None and command["state"] == "GATED"
                return finish("recoverable_gated_startup" if gated else "supervision_lost", not gated, observation)
            try:
                publish(observation)
            except ChannelOverflowError:
                return finish("supervision_lost", True, dict(observation, telemetry_overflow=True, census_complete=False))
            except BusyError:
                pass
            time.sleep(.5)
    except Exception as exc:
        return finish("recoverable_sampler_exception: " + type(exc).__name__ + ": " + str(exc))
    finally:
        output.close()
        control.close()


def run_diagnostics(sample_ro_fd, control_ro_fd, progress_ro_fd, diag_event_rw_fd, job, rules):
    """Optional, independently stallable D. All normal filesystem/driver diagnostics live here.

    diag_event schema research_diagnostics_v2 carries diag_tick_ns and sticky
    events. Missing/stale heartbeat (>12s) means a P warning only. Consent file
    trace-permission.json binds pid/process_start/diag_pid; no argv/tool allowlist.
    diagnostic_delay_s pauses ONLY D, once, for real validation of isolation.
    """
    for fd in (sample_ro_fd, control_ro_fd, progress_ro_fd, diag_event_rw_fd):
        os.set_inheritable(fd, False)
    job, rules = copy.deepcopy(job), copy.deepcopy(rules)
    _validate(job, rules)
    samples, control = Channel(sample_ro_fd), Channel(control_ro_fd)
    progress, events = Channel(progress_ro_fd), Channel(diag_event_rw_fd, writable=True)
    output, seen, nvml, tracer, attempted, delayed = Path(job["output"]), {}, None, None, False, False
    unidentified = {}
    try:
        while True:
            try:
                command = _control(control.read(), job)
                if command["state"] == "STOP":
                    return
                events.write(dict(_identity(job), schema="research_diagnostics_v2", diag_pid=os.getpid(),
                                  diag_start=monitor.process_start(os.getpid()), diag_tick_ns=clock_ns(), events=list(seen.values())))
                if not delayed:
                    delayed = True
                    delay = command.get("diagnostic_delay_s", 0)
                    if type(delay) in (int, float) and math.isfinite(delay) and delay > 0:
                        time.sleep(delay)
                record = samples.read()
                if not validate_sample(record, job):
                    time.sleep(.1)
                    continue
                job.update(guardian_pid=record["guardian_pid"], guardian_start=record["guardian_start"])
                for r in record["owned"]:
                    if r["role"] in ("member", "aux"):
                        job.setdefault("_known" if r["role"] == "member" else "_aux", {})[str(r["pid"])] = r["process_start"]
                tree = monitor.snapshot(job)
                diagnostic = dict(record, diagnostic_processes=tree["processes"], diagnostic_observed_ns=clock_ns())
                live_members = {(r["pid"], r["process_start"]) for r in tree["processes"] if r["role"] == "member"}
                unidentified = {k: v for k, v in unidentified.items() if k in live_members}
                for r in tree["processes"]:
                    if r["role"] != "member":
                        continue
                    key = (r["pid"], r["process_start"])
                    if not all(r.get(k) for k in ("exe", "cmdline", "cwd")) or r["cmdline"] == [""]:
                        first = unidentified.setdefault(key, clock_ns())
                        if clock_ns()-first < 3_000_000_000 or not monitor.alive(*key):
                            continue  # Exit/exec metadata races are not untrusted-code evidence.
                        finding = "recoverable_untrusted"
                    else:
                        unidentified.pop(key, None)
                        finding = monitor.provenance(r, job)
                    if finding != "trusted":
                        seen[(r["pid"], r["process_start"])] = dict(process=r, **{"class": finding},
                            hard=finding == "unauthorized_compute", observed_ns=clock_ns())
                events.write(dict(_identity(job), schema="research_diagnostics_v2", diag_pid=os.getpid(),
                    diag_start=monitor.process_start(os.getpid()), diag_tick_ns=clock_ns(), events=list(seen.values())))
                if rules.get("gpu_monitor"):
                    try:
                        if nvml is None:
                            from scripts.process_gpu_telemetry import NvmlProcessMonitor
                            nvml = NvmlProcessMonitor(rules["gpu_monitor"])
                        diagnostic["per_pid_gpu"] = nvml.sample(record["gpu"]["devices"][0]["total_bytes"],
                            identities={r["pid"]: str(r["process_start"]) for r in tree["processes"]},
                            identity_reader=lambda pid: str(monitor.process_start(pid)))
                    except Exception as exc:
                        diagnostic["per_pid_gpu"] = dict(status="unavailable", reason=str(exc))
                if not attempted and (output / "trace-permission.json").exists():
                    attempted = True
                    permission = monitor.read_json(output / "trace-permission.json")
                    if any(permission[k] != job[k] for k in ("pid", "process_start")) or permission["diag_pid"] != os.getpid():
                        raise ValueError("Trace consent identity mismatch")
                    tracer = subprocess.Popen(["/usr/bin/strace", "-ff", "-ttt", "-T", "-e", "trace=process", "-o",
                        str(output / "native-process"), "-p", str(job["pid"])], stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL, start_new_session=True)
                if tracer and (tracer.poll() is not None or sum(p.stat().st_size for p in output.glob("native-process*")) > monitor.TRACE_BYTES):
                    monitor._stop(tracer)
                    tracer = None
                monitor.atomic_json(output / "resource.json", diagnostic)
                monitor.atomic_json(output / "resource-peaks.json", dict(record.get("peaks", {}),
                    id=job["id"], sample_begin_ns=record["sample_begin_ns"], sample_end_ns=record["sample_end_ns"],
                    publish_ns=record["publish_ns"], scope="sampled_not_unsampled_lifetime_bounds"))
                try:
                    value = progress.read()
                    if all(value.get(k) == job[k] for k in IDENTITY):
                        monitor.atomic_json(output / "progress.json", value)
                except (BusyError, ValueError):
                    pass
                monitor._log(output, "sample", observation=diagnostic)
            except Exception as exc:
                try:
                    events.write(dict(_identity(job), schema="research_diagnostics_v2", diag_tick_ns=clock_ns(),
                                      warning=str(exc), events=list(seen.values())))
                except (BusyError, ChannelOverflowError):
                    pass
            time.sleep(.5)
    finally:
        monitor._stop(tracer)
        if nvml is not None:
            nvml.close()
        for channel in (samples, control, progress, events):
            channel.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("sampler", "diagnostics"))
    for name in ("sample", "control", "progress", "event"):
        parser.add_argument("--" + name + "-fd", type=int, required=name in ("sample", "control"))
    parser.add_argument("--job-json", type=json.loads, required=True)
    parser.add_argument("--rules-json", type=json.loads, required=True)
    args = parser.parse_args()
    if args.role == "sampler":
        run_sampler(args.sample_fd, args.control_fd, args.job_json, args.rules_json)
    elif args.progress_fd is None or args.event_fd is None:
        parser.error("diagnostics requires --progress-fd and --event-fd")
    else:
        run_diagnostics(args.sample_fd, args.control_fd, args.progress_fd, args.event_fd, args.job_json, args.rules_json)


if __name__ == "__main__":
    main()
