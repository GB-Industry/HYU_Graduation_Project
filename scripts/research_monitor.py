"""Linux research guardian, independent of campaign accounting and old STOPs.

Manifest: id, output, pid/process_start, owner_pid/owner_start, started_clock,
runtime_cap_s, config, boot_id; optional guardian_pid/guardian_start, token,
temp_dir, provenance_review. Starts are boot seconds derived from /proc ticks.
Workers must have their own session/process group and inherit TOKEN (default id).
Polling is NOT complete capture of short helpers; strace is diagnostic only.
"""
import ctypes
import json
import math
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
TOKEN = "MACRO2_RESEARCH_JOB_TOKEN"
GIB = 1024**3
LOG_BYTES = 8 * 1024**2
TRACE_BYTES = 64 * 1024**2
HZ = os.sysconf("SC_CLK_TCK")


def clock():
    return time.clock_gettime(time.CLOCK_BOOTTIME)


def _regular(info):
    # An opened old inode may be unlinked by an atomic writer. That is safe.
    if not stat.S_ISREG(info.st_mode) or info.st_nlink > 1:
        raise ValueError("Expected an unaliased regular file")


def atomic_json(path, value, *, durable=False):
    """Atomic runtime publication; scientific durable artifacts use archive I/O.

    Leases and progress are ephemeral control data. A storage fsync must not
    block their publication; their final contents are hashed at job closeout.
    """
    path = Path(path)
    if os.path.lexists(path):
        _regular(path.lstat())
    fd, temporary = tempfile.mkstemp(prefix="." + path.name + "-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="ascii") as stream:
            json.dump(value, stream, allow_nan=False, ensure_ascii=True)
            stream.flush()
            if durable:
                os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def read_json(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "r", encoding="utf-8") as stream:
        before = os.fstat(stream.fileno())
        _regular(before)
        value = json.load(stream)
        after = os.fstat(stream.fileno())
        _regular(after)
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("JSON changed in place")
        return value


def _fields(pid):
    return Path(f"/proc/{pid}/stat").read_text(errors="replace").rsplit(")", 1)[1].split()


def process_start(pid) -> float:
    return int(_fields(pid)[19]) / HZ


def alive(pid, start):
    try:
        fields = _fields(pid)
        return fields[0] not in ("Z", "X") and int(fields[19]) / HZ == start
    except (OSError, ValueError, IndexError, TypeError):
        return False


def identity_gone(pid, start=None):
    """Positive lifetime-end proof; unreadable stat is NOT proof of containment."""
    try:
        fields = _fields(pid)
        return fields[0] in ("Z", "X") or (start is not None and int(fields[19]) / HZ != start)
    except (FileNotFoundError, ProcessLookupError):
        return True
    except (OSError, ValueError, IndexError, TypeError):
        return False


def _record(pid, *, metadata=True):
    try:
        fields = _fields(pid)
        if fields[0] in ("Z", "X"):
            return None
        record = dict(pid=pid, process_start=int(fields[19]) / HZ,
                      ppid=int(fields[1]), pgid=int(fields[2]), sid=int(fields[3]),
                      rss_bytes=max(0, int(fields[21])) * os.sysconf("SC_PAGE_SIZE"),
                      cpu_s=(int(fields[11]) + int(fields[12])) / HZ,
                      threads=int(fields[17]), exe=None, cmdline=None, cwd=None, token=None)
        queries = (("exe", lambda: os.readlink(f"/proc/{pid}/exe")),
                ("cmdline", lambda: Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace").rstrip("\0").split("\0")),
                ("cwd", lambda: os.readlink(f"/proc/{pid}/cwd")))
        for key, query in queries if metadata else ():
            try:
                record[key] = query()
            except OSError:
                pass
        try:
            environment = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
            record["token"] = next((v[len(TOKEN) + 1:].decode(errors="replace")
                                    for v in environment if v.startswith((TOKEN + "=").encode())), None)
            record["token_readable"] = True
        except OSError:
            record["token_readable"] = False
        return record if alive(pid, record["process_start"]) else None
    except (OSError, ValueError, IndexError):
        return None


def snapshot(job, *, metadata=True) -> dict:
    """Live sampled records, aggregate RSS/CPU, complete flag; retains ownership.

    _known contains only previously verified live worker members. resource.json
    persists those records so a parent can clean reparented/token-lost helpers.
    Owner/guardian and explicitly registered query/tracer trees count toward RAM.
    metadata=False never reads exe/cwd/cmdline. Token discovery remains mandatory:
    unreadable stat or potentially owned same-user tokens make it incomplete.
    """
    records, unreadable = {}, []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        pid = int(p.name)
        record = _record(pid) if metadata else _record(pid, metadata=False)
        if record is not None:
            records[pid] = record
        elif not metadata and not identity_gone(pid):
            try:
                if p.stat().st_uid == os.getuid():
                    unreadable.append(pid)
            except FileNotFoundError:
                pass
    known = job.get("_known", {})
    members = {pid for pid, r in records.items() if known.get(str(pid)) == r["process_start"]}
    worker = records.get(job["pid"])
    if worker and worker["process_start"] == job["process_start"]:
        members.add(job["pid"])
    anchored = any(records[p]["sid"] == records[p]["pgid"] == job["pid"] for p in members)
    members.update(p for p, r in records.items() if
                   (anchored and r["sid"] == r["pgid"] == job["pid"]) or
                   (r["token"] == job.get("token", job["id"]) and r["process_start"] >= job["process_start"]))
    protected = {job[key]: role for key, start, role in
                 (("owner_pid", "owner_start", "owner"), ("guardian_pid", "guardian_start", "guardian"))
                 if key in job and job[key] in records and records[job[key]]["process_start"] == job[start]}
    auxiliary = {p for p, r in records.items() if job.get("_aux", {}).get(str(p)) == r["process_start"]}
    previous = None
    while previous != (len(members), len(auxiliary)):
        previous = len(members), len(auxiliary)
        for p, r in records.items():
            parent = records.get(r["ppid"])
            if parent and parent["process_start"] <= r["process_start"] and alive(parent["pid"], parent["process_start"]):
                if r["ppid"] in members:
                    members.add(p)
                if r["ppid"] in auxiliary or (protected.get(r["ppid"]) == "guardian" and r["ppid"] != job["owner_pid"]):
                    auxiliary.add(p)
    members.difference_update(protected)
    auxiliary.difference_update(members | protected.keys())
    live = alive if metadata else lambda pid, start: not identity_gone(pid, start)
    missing = {int(p): start for p, start in {**known, **job.get("_aux", {})}.items()
               if int(p) not in records and live(int(p), start)}
    expected = [(job["pid"], job["process_start"])] + [
        (job[k], job[s]) for k, s in (("owner_pid", "owner_start"), ("guardian_pid", "guardian_start")) if k in job]
    job["_known"] = {**{str(p): start for p, start in missing.items() if str(p) in known},
                     **{str(p): records[p]["process_start"] for p in members}}
    job["_aux"] = {**{str(p): start for p, start in missing.items() if str(p) not in known},
                   **{str(p): records[p]["process_start"] for p in auxiliary}}
    selected = [dict(records[p], role=protected.get(p, "member" if p in members else "aux"))
                for p in sorted(members | auxiliary | protected.keys())]
    token_gaps = []
    if not metadata:
        for pid, r in records.items():
            if (pid in members | auxiliary | protected.keys() or r.get("token_readable", True)
                    or r["process_start"] < job["process_start"] or identity_gone(pid, r["process_start"])):
                continue
            try:
                if Path(f"/proc/{pid}").stat().st_uid == os.getuid():
                    token_gaps.append(pid)
            except FileNotFoundError:
                pass
    ownership_complete = not (missing or unreadable or token_gaps) and all(p in records or not live(p, start) for p, start in expected)
    return dict(id=job["id"], pid=job["pid"], process_start=job["process_start"], boot_id=job["boot_id"],
                at_clock=clock(), processes=selected, rss_bytes=sum(r["rss_bytes"] for r in selected),
                cpu_s=sum(r["cpu_s"] for r in selected),
                ownership_complete=ownership_complete,
                complete=ownership_complete and (not metadata or all(r["role"] in ("owner", "guardian") or
                    (r["exe"] and r["cmdline"] and r["cwd"]) for r in selected)),
                ownership_gaps=dict(identities=sorted(missing), stat=unreadable, token=token_gaps))


def provenance(record, job):
    """No argv allowlist. Only identity-bound causal review escalates suspicion."""
    for review in job.get("provenance_review", []):
        if (review.get("pid"), review.get("process_start")) == (record["pid"], record["process_start"]) and (
                review.get("finding") in ("independent_training", "external_project") and review.get("evidence")):
            return "unauthorized_compute"
    exe = Path(record["exe"]).resolve()
    temporary = Path(job.get("temp_dir", Path(job["output"]) / "compiler-tmp")).resolve()
    roots = [Path(p).resolve() for p in ("/usr", "/bin", "/sbin", ROOT,
                                        ROOT.with_name("boulder_prototype-stage6") / ".venv", temporary,
                                        Path(sys.executable).resolve().parents[1])]
    for parent in exe.parents:
        cfg = parent / "pyvenv.cfg"
        if cfg.is_file() and all(p.stat().st_uid == os.getuid() for p in (parent, cfg, exe)):
            roots.append(parent)
            break
    if not any(exe.is_relative_to(root) for root in roots):
        return "recoverable_untrusted"
    if "python" in exe.name.lower():
        args = iter(record["cmdline"][1:])
        for arg in args:
            if arg in ("-W", "-X"):
                next(args, None)
            elif arg.startswith(("-c", "-m")) or arg == "-":
                break
            elif not arg.startswith("-"):
                script = (Path(record["cwd"]) / arg).resolve()
                if not any(script.is_relative_to(p) for p in (ROOT, temporary)):
                    return "recoverable_untrusted"
                break
    return "trusted"


def _signal(pid, start, sig):
    # The project's standalone Python omits os/signal pidfd wrappers.
    libc = ctypes.CDLL(None, use_errno=True)
    libc.pidfd_open.argtypes = [ctypes.c_int, ctypes.c_uint]
    libc.pidfd_send_signal.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint]
    fd = libc.pidfd_open(pid, 0)
    if fd < 0:
        if alive(pid, start):
            raise OSError(ctypes.get_errno(), "pidfd_open failed")
        return
    try:
        if alive(pid, start) and libc.pidfd_send_signal(fd, sig, None, 0) and alive(pid, start):
            raise OSError(ctypes.get_errno(), "pidfd_send_signal failed")
    finally:
        os.close(fd)


def cleanup(job, timeout_s=10) -> bool:
    """Stop isolated worker group and verified members/aux, never owner/guardian."""
    if job["boot_id"] != Path("/proc/sys/kernel/random/boot_id").read_text().strip():
        return False
    try:
        saved = read_json(Path(job["output"]) / "resource.json")
        if all(saved.get(k) == job[k] for k in ("id", "pid", "process_start", "boot_id")):
            for r in saved["processes"]:
                if r["role"] in ("member", "aux"):
                    job.setdefault("_known" if r["role"] == "member" else "_aux", {})[str(r["pid"])] = r["process_start"]
    except (OSError, ValueError, KeyError):
        pass
    end = clock() + timeout_s
    try:
        first = True
        while True:
            tree = snapshot(job)  # Preserve reparented group identities BEFORE killpg.
            targets = [r for r in tree["processes"] if r["role"] in ("member", "aux") and r["pid"] != os.getpid()]
            if not targets and tree.get("ownership_complete", tree["complete"]):
                try:
                    atomic_json(Path(job["output"]) / ("cleanup-observation-" + str(os.getpid()) + ".json"),
                        dict(verified=True, at_clock=clock(), census=tree))
                except OSError:
                    pass  # Diagnostic I/O is not evidence of surviving compute.
                return True
            sig = signal.SIGTERM if first else signal.SIGKILL
            group = [r for r in targets if r["sid"] == r["pgid"] == job["pid"]]
            if group and job["pid"] != os.getpgrp() and not any(
                    r["pgid"] == job["pid"] and r["role"] in ("owner", "guardian") for r in tree["processes"]):
                if any(alive(r["pid"], r["process_start"]) for r in group):
                    try:
                        os.killpg(job["pid"], sig)
                    except ProcessLookupError:
                        pass
            for r in targets:
                _signal(r["pid"], r["process_start"], sig)
            if clock() >= end:
                atomic_json(Path(job["output"]) / ("cleanup-observation-" + str(os.getpid()) + ".json"),
                    dict(verified=False, at_clock=clock(), reason="Owned census unresolved after cleanup window", census=tree))
                return False
            time.sleep(min(.1, max(0, end - clock())))
            first = False
    except (OSError, ValueError):
        return False


def _log(output, kind, **fields):
    path = Path(output) / "monitor.jsonl"
    data = json.dumps(dict(at_clock=clock(), kind=kind, **fields), ensure_ascii=True, allow_nan=False) + "\n"
    if len(data) > LOG_BYTES // 2:
        data = json.dumps(dict(kind="warning", reason="Oversized diagnostic omitted")) + "\n"
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    with os.fdopen(fd, "a", encoding="ascii") as stream:
        _regular(os.fstat(stream.fileno()))
        if os.fstat(stream.fileno()).st_size + len(data) > LOG_BYTES:
            os.replace(path, path.with_name("monitor.jsonl.1"))
            fresh = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fresh, "w", encoding="ascii") as replacement:
                replacement.write('{"kind":"warning","reason":"Diagnostic log rotated; not complete history"}\n' + data)
        else:
            stream.write(data)


def query_gpu(job):
    """Mandatory total-device sample; snapshot includes the live query's RAM."""
    fields = "memory.used,memory.total,memory.free,temperature.gpu,ecc.errors.uncorrected.volatile.total,ecc.errors.uncorrected.aggregate.total"
    args = ["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits"]
    if job.get("_gpu_uuid"):
        args += ["--id=" + job["_gpu_uuid"]]
    started = clock()
    query = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, start_new_session=True)
    try:
        job.setdefault("_aux", {})[str(query.pid)] = process_start(query.pid)
        tree = snapshot(job)
        stdout, _ = query.communicate(timeout=max(.001, 2 - (clock() - started)))
        if query.returncode:
            raise RuntimeError("nvidia-smi failed")
        devices = []
        for line in stdout.splitlines():
            used, total, free, temperature, volatile, aggregate = [v.strip() for v in line.split(",")]
            devices.append(dict(used_bytes=int(used) * 1024**2, total_bytes=int(total) * 1024**2,
                                free_bytes=int(free) * 1024**2, temperature_c=float(temperature),
                                ecc_uncorrected=[None if v in ("N/A", "[N/A]", "Not Supported", "[Not Supported]") else int(v)
                                                 for v in (volatile, aggregate)]))
        return dict(devices=devices, tree=tree)
    finally:
        if query.poll() is None:
            query.kill()
        query.communicate()


def _stop(process):
    try:
        if process and process.poll() is None:
            process.terminate()
            process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
    except ProcessLookupError:
        pass


def watch(owned_path, authorization_path, *, gpu_query=None, memory_query=None,
          sleep=time.sleep, nvml_factory=None):
    """Publish resource.json leases only after complete mandatory samples.

    Inject gpu_query(job)->{devices:[...], tree?:snapshot}, memory_query()->
    {available_bytes:...}, sleep(seconds), nvml_factory(pin) for CPU-only tests.
    Returns an event dict, or None on normal worker exit/stop-monitor. The parent
    owns campaign STOP and must separately stop this guardian if it stalls.
    """
    job = read_json(owned_path)
    output = Path(job["output"])
    job.setdefault("guardian_pid", os.getpid())
    job.setdefault("guardian_start", process_start(os.getpid()))
    tracer = nvml = None
    attempted = False
    seen = {}
    failed_since = None
    previous_count = 0
    peaks = dict(samples=0, rss_bytes=0, device_used_bytes=0, temperature_c=0., minimum_available_bytes=None)

    def log(kind, **fields):
        try:
            _log(output, kind, **fields)
        except (OSError, ValueError):
            pass  # Diagnostic persistence must not break aggregate enforcement.

    def finish(classification, reason, hard=False, **evidence):
        event = dict(id=job["id"], at_clock=clock(), **{"class": classification}, reason=reason, **evidence)
        try:
            atomic_json(output / ("hard_event.json" if hard else "job_event.json"), event)
        finally:
            event["cleanup_complete"] = cleanup(job)
        if not event["cleanup_complete"] and not hard:
            event.update({"class": "supervision_lost", "reason": "Worker cleanup could not be verified"})
            hard = True
        atomic_json(output / ("hard_event.json" if hard else "job_event.json"), event)
        return event

    try:
        while not (output / "stop-monitor").exists():
            if not alive(job["owner_pid"], job["owner_start"]):
                return finish("recoverable_launcher_lost", "Launcher exited")
            if not alive(job["pid"], job["process_start"]):
                if not cleanup(job):
                    return finish("supervision_lost", "Cleanup after worker exit failed", True)
                return None
            if clock() >= job["started_clock"] + job["runtime_cap_s"] - 15:
                return finish("recoverable_deadline", "Cleanup reserve reached")
            sampled_at = clock()
            try:
                rules = read_json(authorization_path)
                if (rules.get("schema") != "research_local_v1" or rules.get("authorization_id") != "macro2-research-mode-v1"
                        or type(rules.get("max_workers")) is not int or rules["max_workers"] != 1
                        or type(rules.get("aggregate_runtime_s")) is not int or rules["aggregate_runtime_s"] != 172800
                        or job["boot_id"] != Path("/proc/sys/kernel/random/boot_id").read_text().strip()
                        or job["guardian_pid"] != os.getpid() or not alive(os.getpid(), job["guardian_start"])):
                    return finish("supervision_lost", "Invalid fresh research authority/guardian identity", True)
                tree = snapshot(job)
                if memory_query is None:
                    from scripts import long_stage2_campaign as purelong
                    memory = purelong.memory_snapshot()
                else:
                    memory = memory_query()
                # Enforce known unsafe RAM before querying any driver.
                if tree["rss_bytes"] > 8 * GIB or memory["available_bytes"] < 8 * GIB:
                    return finish("unsafe_resources", "RSS/host reserve exceeded", True)
                job["_gpu_uuid"] = rules.get("gpu_monitor", {}).get("gpu_uuid")
                gpu = (gpu_query or query_gpu)(job)
                # Retain both RSS brackets, including the live query/helper tree.
                tree = dict(gpu.get("tree", tree), rss_bytes=max(tree["rss_bytes"], gpu.get("tree", tree)["rss_bytes"]))
                for d in gpu["devices"]:
                    values = [d[k] for k in ("used_bytes", "total_bytes", "free_bytes", "temperature_c")]
                    if (tree["rss_bytes"] > 8 * GIB or d["used_bytes"] > 5 * GIB or d["free_bytes"] < GIB
                            or d["temperature_c"] >= 83 or any(v is not None and v > 0 for v in d["ecc_uncorrected"])):
                        return finish("unsafe_resources", "Device/RAM resource or hardware limit", True)
                    if (not all(math.isfinite(v) and v >= 0 for v in values) or d["total_bytes"] <= 0
                            or d["used_bytes"] + d["free_bytes"] > d["total_bytes"]
                            or any(v is not None and (type(v) is not int or v < 0) for v in d["ecc_uncorrected"])):
                        raise ValueError("Incomplete device sample")
                if (not tree["complete"] or not gpu["devices"] or not math.isfinite(memory["available_bytes"])
                        or not math.isfinite(tree["rss_bytes"]) or tree["rss_bytes"] < 0):
                    raise ValueError("Incomplete mandatory CPU/GPU sample")
                completed_at = clock()
                for r in tree["processes"]:
                    if r["role"] != "member":
                        continue
                    result = provenance(r, job)
                    if result != "trusted":
                        return finish(result, "Process provenance requires causal review", result == "unauthorized_compute", process=r)
                    key = (r["exe"], tuple(r["cmdline"]))
                    if key not in seen:
                        log("warning", reason="New trusted command (diagnostic, not an allowlist)", process=r)
                        seen[key] = True
                        if len(seen) > 512:
                            seen.pop(next(iter(seen)))
                count = len(job.get("_known", {}))
                if previous_count and count > 2 * previous_count:
                    log("warning", reason="Child spike (diagnostic only)", count=count)
                previous_count = count
                if rules.get("gpu_monitor"):
                    try:
                        if nvml is None:
                            from scripts.process_gpu_telemetry import NvmlProcessMonitor
                            nvml = (nvml_factory or NvmlProcessMonitor)(rules["gpu_monitor"])
                        gpu["per_pid"] = nvml.sample(gpu["devices"][0]["total_bytes"],
                            identities={r["pid"]: str(r["process_start"]) for r in tree["processes"]},
                            identity_reader=lambda pid: str(process_start(pid)))
                        if gpu["per_pid"]["status"] != "complete":
                            log("warning", reason="Optional per-PID GPU attribution incomplete")
                    except Exception as exc:
                        gpu["per_pid"] = dict(status="unavailable", reason=str(exc))
                        log("warning", reason="Optional per-PID GPU telemetry failed: " + str(exc))
                if not attempted and (output / "trace-permission.json").exists():
                    attempted = True
                    try:
                        permission = read_json(output / "trace-permission.json")
                        if any(permission[k] != job[k] for k in ("pid", "process_start", "guardian_pid")):
                            raise ValueError("Trace consent identity mismatch")
                        tracer = subprocess.Popen(["strace", "-ff", "-ttt", "-T", "-e", "trace=process", "-o",
                            str(output / "native-process"), "-p", str(job["pid"])],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
                        job.setdefault("_aux", {})[str(tracer.pid)] = process_start(tracer.pid)
                    except (OSError, ValueError, KeyError) as exc:
                        log("warning", reason="Native trace unavailable: " + str(exc))
                try:
                    if tracer and (tracer.poll() is not None or sum(p.stat().st_size for p in output.glob("native-process*")) > TRACE_BYTES):
                        _stop(tracer)
                        log("warning", reason="Native trace stopped/unavailable or exceeded 64 MiB; aggregate monitoring continues")
                        tracer = None
                except OSError as exc:
                    _stop(tracer)
                    tracer = None
                    log("warning", reason="Native trace diagnostic failed: " + str(exc))
                gpu.pop("tree", None)
                if clock() - sampled_at >= 12:
                    return finish("supervision_lost", "Resource sample stalled for 12 seconds", True)
                completed = dict(tree, at_clock=completed_at, guardian_pid=os.getpid(), guardian_start=job["guardian_start"],
                                 guardian_ready=True, memory=memory, gpu=gpu)
                atomic_json(output / "resource.json", completed)
                peaks.update(samples=peaks["samples"] + 1, rss_bytes=max(peaks["rss_bytes"], tree["rss_bytes"]),
                    device_used_bytes=max(peaks["device_used_bytes"], *(d["used_bytes"] for d in gpu["devices"])),
                    temperature_c=max(peaks["temperature_c"], *(d["temperature_c"] for d in gpu["devices"])),
                    minimum_available_bytes=memory["available_bytes"] if peaks["minimum_available_bytes"] is None else
                        min(peaks["minimum_available_bytes"], memory["available_bytes"]))
                atomic_json(output / "resource-peaks.json", peaks | dict(id=job["id"], at_clock=clock(), scope="sampled_not_unsampled_lifetime_bounds"))
                log("sample", rss_bytes=tree["rss_bytes"], processes=len(tree["processes"]),
                    devices=gpu["devices"], available_bytes=memory["available_bytes"])
                failed_since = None
            except Exception as exc:
                log("warning", reason="Incomplete sampling: " + str(exc))
                failed_since = sampled_at if failed_since is None else failed_since
                if clock() - failed_since >= 12:
                    return finish("supervision_lost", "Mandatory sampling could not recover for 12 seconds", True)
            sleep(max(0., .5 - (clock() - sampled_at)))
        return None
    finally:
        _stop(tracer)
        if nvml is not None:
            try:
                nvml.close()
            except Exception as exc:
                log("warning", reason="Optional NVML shutdown failed: " + str(exc))
