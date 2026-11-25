#!/usr/bin/env python3
"""Independent, stdlib-only local job runner; no worker or training semantics.

Runner(root=...).run(config_dict, argv, runtime_s=3600, planned_interrupt_s=None,
                     retries=0, env=None) returns a JSON-serializable receipt.
Config is recorded verbatim, including its seed/authorization supplied by Main.
Each literal {output} in argv becomes the run directory; TRACK_A_RUN_DIR is also
set. Retries reuse exactly that command and directory, never guess checkpoints.
runtime_s is a per-attempt wall deadline; cleanup also counts against the grant.
CLI: python scripts/local_training_runner.py [options] config.json -- command ...
"""

import argparse
from contextlib import contextmanager, ExitStack
import ctypes
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import zipfile

REPO = Path(__file__).resolve().parents[1]
LOCAL_GPU = "GPU-da1a0131-df5a-2381-624e-f2a2d82653ab"
GPU = os.environ.get("TRACK_A_GPU_UUID", LOCAL_GPU)
if re.fullmatch(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", GPU) is None:
    raise ValueError("TRACK_A_GPU_UUID must be a full device UUID")
GPU_LOCK = Path("/tmp/macro2-execution-" + GPU + ".lock")
GIB = 1024 ** 3
GRANT_S = 48 * 3600
POLL_S, CHECKPOINT_S, TERM_S, KILL_S = 2., 30., 5., 2.


def _acquire_lock(path):
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        opened, named = os.fstat(fd), path.lstat()
        if (not stat.S_ISREG(opened.st_mode) or opened.st_uid != os.getuid() or opened.st_nlink != 1
                or (opened.st_dev, opened.st_ino) != (named.st_dev, named.st_ino)):
            raise ValueError("Invalid local lock: " + str(path))
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return os.fdopen(fd, "r+")
    except BaseException:
        os.close(fd)
        raise


def atomic_json(path, value):
    """Publish JSON in the destination filesystem, without exposing partial data."""
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix="." + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _capture(argv, cwd=None):
    return subprocess.run(argv, cwd=cwd, capture_output=True, text=True,
                          check=True, timeout=2).stdout.strip()


def parse_gpu(text):
    used, free, temperature = map(float, text.strip().split(","))
    if not all(math.isfinite(v) and v >= 0 for v in (used, free, temperature)):
        raise ValueError("Invalid GPU sample")
    return dict(gpu_used_bytes=used * 1024 ** 2, gpu_free_bytes=free * 1024 ** 2,
                gpu_temperature_c=temperature)


def resources(root, rss=0):
    sample = dict(rss_bytes=rss, unsafe=[], unavailable=[])
    probes = {
        "memory": lambda: dict(mem_available_bytes=int(dict(
            line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines()
        )["MemAvailable"].split()[0]) * 1024),
        "disk": lambda: dict(disk_free_bytes=shutil.disk_usage(root).free),
        "gpu": lambda: gpu_sample(),
    }
    for name, probe in probes.items():
        try:
            sample.update(probe())
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            sample["unavailable"].append(name + ": " + str(exc))
    if GPU != LOCAL_GPU and "mem_available_bytes" in sample:
        sample["mem_available_bytes"] = cgroup_memory_headroom(sample["mem_available_bytes"])
    cap = min(5 * GIB, sample.get("gpu_total_bytes", 6 * GIB)-GIB) if GPU == LOCAL_GPU else (
        sample.get("gpu_total_bytes", GIB)-max(GIB, sample.get("gpu_total_bytes", GIB)*.15))
    for key, limit, low in (("rss_bytes", (8 if GPU == LOCAL_GPU else 48) * GIB, False),
            ("mem_available_bytes", 8 * GIB, True), ("disk_free_bytes", 5 * GIB, True),
            ("gpu_used_bytes", cap, False), ("gpu_free_bytes", GIB, True)):
        if key in sample and (sample[key] < limit if low else sample[key] > limit):
            sample["unsafe"].append(key)
    if sample.get("gpu_temperature_c", 0) >= 83:
        sample["unsafe"].append("gpu_temperature_c")
    return sample


def cgroup_memory_headroom(available):
    """Respect any visible cgroup-v2 limit, including tighter ancestors."""
    mount = Path("/sys/fs/cgroup")
    try:
        group = next(line[3:] for line in Path("/proc/self/cgroup").read_text().splitlines()
                     if line.startswith("0::"))
        path = mount / group.lstrip("/")
        if not path.is_dir():
            path = mount  # Common when the container mounts its own scope as root.
        for scope in (path, *path.parents):
            if not scope.is_relative_to(mount):
                break
            limit = scope / "memory.max"
            if limit.is_file():
                value = limit.read_text().strip()
                if value != "max":
                    used = int((scope / "memory.current").read_text())
                    available = min(available, max(0, int(value)-used))
    except (OSError, ValueError, StopIteration):
        pass  # Retain the ordinary host-room and process-tree RSS guards.
    return available


def gpu_sample():
    used, free, temperature, total, utilization = _capture(["nvidia-smi", "-i", GPU,
        "--query-gpu=memory.used,memory.free,temperature.gpu,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits"]).split(",")
    sample = parse_gpu(",".join((used, free, temperature)))
    total, utilization = float(total), float(utilization)
    if not (math.isfinite(total) and (total*1024**2 >= sample["gpu_used_bytes"] + sample["gpu_free_bytes"])
            and 0 <= utilization <= 100):
        raise ValueError("Invalid capacity/utilization")
    return sample | dict(gpu_total_bytes=total*1024**2, gpu_utilization_percent=utilization)


def _foreign_compute():
    text = _capture(["nvidia-smi", "-i", GPU, "--query-compute-apps=gpu_uuid,pid",
                     "--format=csv,noheader,nounits"])
    return [int(pid) for row in text.splitlines() if row.strip()
            for device, pid in [row.split(",")] if device.strip() == GPU]


def _user_cgroup(pid):
    scope = None
    try:
        group = next(line[3:] for line in Path("/proc/self/cgroup").read_text().splitlines()
                     if line.startswith("0::"))
        parent = Path("/sys/fs/cgroup") / group.lstrip("/")
        if "user.slice" not in parent.parts:
            return None
        scope = Path(tempfile.mkdtemp(prefix="track-a-local-", dir=parent))
        (scope / "cgroup.procs").write_text(str(pid))
        return scope
    except (OSError, StopIteration):
        if scope is not None:
            try:
                scope.rmdir()
            except OSError:
                pass
        return None  # Delegation is optional; never ask systemd for privileges.


def _tree(pgid, known, baseline, scope=None):
    if scope is not None:
        try:
            known.update(map(int, (scope / "cgroup.procs").read_text().split()))
        except OSError:
            pass
    table = {}
    for entry in Path("/proc").iterdir():
        if entry.name.isdecimal():
            try:
                fields = (entry / "stat").read_text().rsplit(") ", 1)[1].split()
                table[int(entry.name)] = (int(fields[1]), int(fields[2]), fields[0],
                                          int(fields[21]) * os.sysconf("SC_PAGE_SIZE"))
            except (OSError, ValueError, IndexError):
                continue  # Processes may disappear while /proc is being sampled.
    # A subreaper also adopts double-forked descendants that left the group.
    known.update(pid for pid, (ppid, group, _, _) in table.items()
                 if group == pgid or (ppid == os.getpid() and pid not in baseline))
    previous = -1
    while previous != len(known):
        previous = len(known)
        known.update(pid for pid, row in table.items() if row[0] in known)
    live = {pid for pid in known if pid in table and table[pid][2] not in ("Z", "X")}
    return live, sum(table[pid][3] for pid in live)


@contextmanager
def _control():
    handlers, libc, previous = {}, None, ctypes.c_int()
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(37, ctypes.byref(previous), 0, 0, 0) != 0:
            libc = None
        elif libc.prctl(36, 1, 0, 0, 0) != 0:
            libc = None
    except (OSError, AttributeError):
        libc = None
    def interrupted(signum, frame):
        raise KeyboardInterrupt("Runner received signal " + str(signum))
    try:
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGTERM):
                handlers[sig] = signal.signal(sig, interrupted)
        yield
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        if libc is not None:
            libc.prctl(36, previous.value, 0, 0, 0)


def _signal(proc, known, sig):
    try:
        os.killpg(proc.pid, sig)
    except ProcessLookupError:
        pass
    for pid in known - {proc.pid}:
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            pass


def _cleanup(proc, known, baseline, scope=None):
    for sig, grace in ((signal.SIGTERM, TERM_S), (signal.SIGKILL, KILL_S)):
        live, _ = _tree(proc.pid, known, baseline, scope)
        if scope is not None and sig == signal.SIGKILL:
            try:
                (scope / "cgroup.kill").write_text("1")
            except OSError:
                pass
        _signal(proc, live, sig)
        until = time.monotonic() + grace
        while live and time.monotonic() < until:
            proc.poll()
            time.sleep(.02)
            live, _ = _tree(proc.pid, known, baseline, scope)
            if sig == signal.SIGKILL:
                _signal(proc, live, sig)
        if not live:
            break
    proc.poll()
    for pid in known - {proc.pid}:
        try:
            os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            pass
    return not live and proc.returncode is not None


def _source(repo):
    if (repo / "track_a_package_manifest.json").is_file():
        from scripts.pack_track_a import verify_package
        return verify_package(repo)["source"]
    paths = [p for directory in ("scripts", "src", "tests", "configs")
             for p in (repo / directory).rglob("*")
             if p.is_file() and p.suffix in (".py", ".json", ".toml", ".yaml", ".yml")]
    paths += [p for p in repo.iterdir() if p.is_file() and
              (p.suffix == ".py" or p.name.startswith(("requirements", "pyproject")))]
    return dict(commit=_capture(["git", "rev-parse", "HEAD"], repo),
                dirty=bool(_capture(["git", "status", "--porcelain"], repo)),
                sha256={str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in sorted(paths)})


class Runner:
    def __init__(self, root=None, repo=REPO):
        self.repo = Path(repo).resolve()
        self.root = Path(root or self.repo / "outputs/track-a-local-v1").resolve()

    def _log(self, **event):
        with (self.root / "runs.jsonl").open("a") as stream:
            stream.write(json.dumps(event, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def _account(self, boot, recover=True):
        path, starts, total = self.root / "runs.jsonl", {}, 0.
        for line in path.read_text().splitlines() if path.exists() else ():
            row = json.loads(line)
            key = (row.get("run"), row.get("attempt"))
            if row["event"] == "start":
                starts[key] = row
            elif row["event"] == "end":
                starts.pop(key, None)
                total += row["active_s"]
        for (run, attempt), row in starts.items():
            elapsed = (time.monotonic() - row["monotonic_s"] if row["boot"] == boot
                       else time.time() - row["utc_s"])
            elapsed = elapsed if elapsed >= 0 else GRANT_S
            if recover:
                self._log(event="end", run=run, attempt=attempt, status="recovered",
                          active_s=elapsed, utc_s=time.time())
            total += elapsed
        return total

    def _preflight(self, run):
        for poll in range(3):
            sample = resources(self.root)
            try:
                sample["foreign_compute"] = _foreign_compute()
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                sample["unavailable"].append("compute: " + str(exc))
            self._log(event="warning" if sample["unavailable"] else "preflight",
                      phase="preflight", run=run, **sample)
            if sample["unsafe"]:
                return "resource_unsafe"
            if sample.get("foreign_compute"):
                return "foreign_compute"
            if not sample["unavailable"]:
                return None
            if poll < 2:
                time.sleep(POLL_S)
        return "monitoring_unavailable"

    def _execute(self, argv, environment, directory, deadline, planned, run, attempt, lock_fds=()):
        baseline = {int(p.name) for p in Path("/proc").iterdir() if p.name.isdecimal()}
        known, proc, scope, status, misses = set(), None, None, "crashed", 0
        with (directory / "stdout.log").open("ab") as stdout, \
                (directory / "stderr.log").open("ab") as stderr:
            try:
                proc = subprocess.Popen(argv, cwd=self.repo, env=environment, stdout=stdout,
                                        stderr=stderr, start_new_session=True, pass_fds=lock_fds)
                scope = _user_cgroup(proc.pid)
                checkpoint_until, next_poll = None, 0.
                while proc.poll() is None:
                    now = time.monotonic()
                    if now >= next_poll:
                        _, rss = _tree(proc.pid, known, baseline, scope)
                        sample = resources(self.root, rss)
                        self._log(event="warning" if sample["unavailable"] else "sample",
                                  run=run, attempt=attempt, **sample)
                        misses = misses + 1 if sample["unavailable"] else 0
                        if sample["unsafe"] or misses >= 3:
                            status = "resource_unsafe" if sample["unsafe"] else "monitoring_unavailable"
                            break
                        now = time.monotonic()
                        next_poll = now + POLL_S
                    if checkpoint_until is None and now >= deadline:
                        status = "planned_interrupt" if planned else "deadline"
                        proc.send_signal(signal.SIGUSR1)
                        checkpoint_until = now + CHECKPOINT_S
                    if checkpoint_until is not None and now >= checkpoint_until:
                        break
                    time.sleep(min(.05, POLL_S))
                else:
                    if checkpoint_until is None:
                        status = "succeeded" if proc.returncode == 0 else "crashed"
            except (KeyboardInterrupt, InterruptedError):
                status = "interrupted"
            except Exception as exc:
                self._log(event="warning", run=run, attempt=attempt, message=str(exc))
                status = "runner_error"
            finally:
                # A second terminal signal must not interrupt process teardown.
                handlers = ({sig: signal.signal(sig, signal.SIG_IGN)
                    for sig in (signal.SIGINT, signal.SIGTERM)}
                    if threading.current_thread() is threading.main_thread() else {})
                try:
                    clean = proc is None or _cleanup(proc, known, baseline, scope)
                    if scope is not None:
                        try:
                            scope.rmdir()
                        except OSError:
                            pass
                finally:
                    for sig, handler in handlers.items():
                        signal.signal(sig, handler)
        return dict(status=status if clean else "cleanup_failed",
                    returncode=proc.returncode if proc else None)

    def run(self, config, command, runtime_s=3600, planned_interrupt_s=None, retries=0, env=None):
        if not math.isfinite(runtime_s) or runtime_s <= 0 or type(retries) is not int or not 0 <= retries <= 2:
            raise ValueError("Positive finite runtime and retries in 0..2 required")
        if planned_interrupt_s is not None and (not math.isfinite(planned_interrupt_s)
                or not 0 < planned_interrupt_s <= runtime_s):
            raise ValueError("planned_interrupt_s must be in (0, runtime_s]")
        if not command or isinstance(command, (str, bytes)):
            raise ValueError("command must be a nonempty argv list")
        config = json.loads(json.dumps(config, allow_nan=False))
        if not isinstance(config, dict):
            raise ValueError("config must be a JSON object")
        self.root.mkdir(parents=True, exist_ok=True)
        directory = self.root / (time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:12])
        directory.mkdir()
        run = directory.name
        argv = [str(arg).replace("{output}", str(directory)) for arg in command]
        environment = dict(os.environ)
        environment.update(env or {})
        environment["TRACK_A_RUN_DIR"] = str(directory)
        environment.setdefault("CUDA_VISIBLE_DEVICES", GPU)
        runtime_keys = {"PATH", "PYTHONPATH", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "MUJOCO_GL",
            "PYOPENGL_PLATFORM", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "TRACK_A_RUN_DIR"}
        runtime_keys.update(k for k in environment if k.startswith(("JAX_", "XLA_", "WARP_")))
        runtime_keys.update(env or {})
        metadata = dict(config=config, seed=config.get("seed"), command=argv, runtime_s=runtime_s,
            planned_interrupt_s=planned_interrupt_s, retries=retries, source=_source(self.repo),
            env={key: ("[redacted]" if any(word in key.upper() for word in
                ("TOKEN", "SECRET", "PASSWORD", "CREDENTIAL", "KEY")) else value)
                for key, value in environment.items() if key in runtime_keys}, python=sys.version, platform=platform.platform(),
            dependencies={d.metadata["Name"]: d.version for d in importlib.metadata.distributions()})
        atomic_json(directory / "run.json", metadata)
        (directory / "run.json").chmod(0o400)
        with zipfile.ZipFile(directory/"source.zip", "x", compression=zipfile.ZIP_DEFLATED) as bundle:
            for name, digest in metadata["source"]["sha256"].items():
                data = (self.repo/name).read_bytes()
                if hashlib.sha256(data).hexdigest() != digest:
                    raise RuntimeError("Source changed during capture: "+name)
                bundle.writestr(name, data)
        receipt = dict(run_dir=str(directory), status="busy", attempts=[], active_s=0., grant_s=GRANT_S)
        with ExitStack() as stack:
            try:
                locks = [stack.enter_context(_acquire_lock(p)) for p in (self.root / ".account.lock", GPU_LOCK)]
            except BlockingIOError:
                atomic_json(directory / "receipt.json", receipt)
                return receipt
            with _control():
                boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
                total = self._account(boot, recover=False)
                for attempt in range(retries + 1):
                    # Reserve teardown plus a bounded telemetry call and poll margin.
                    reserve = CHECKPOINT_S + TERM_S + KILL_S + POLL_S + 2
                    if GRANT_S - total <= reserve:
                        receipt["status"] = "budget_exhausted"
                        break
                    try:
                        refusal = self._preflight(run)
                    except (KeyboardInterrupt, InterruptedError):
                        refusal = "interrupted"
                    if refusal:
                        receipt["status"] = refusal
                        break
                    # Do not close unknown-duration jobs while compute is still busy.
                    total = self._account(boot)
                    remaining = GRANT_S - total
                    if remaining <= reserve:
                        receipt["status"] = "budget_exhausted"
                        break
                    duration = min(runtime_s, remaining - reserve)
                    planned = planned_interrupt_s is not None and planned_interrupt_s <= duration
                    start = time.monotonic()
                    self._log(event="start", run=run, attempt=attempt, monotonic_s=start,
                              utc_s=time.time(), boot=boot)
                    result = self._execute(argv, environment, directory,
                         start + (planned_interrupt_s if planned else duration), planned, run, attempt,
                         tuple(lock.fileno() for lock in locks))
                    elapsed = time.monotonic() - start
                    self._log(event="cleanup_pending" if result["status"] == "cleanup_failed" else "end",
                              run=run, attempt=attempt, utc_s=time.time(),
                              active_s=elapsed, **result)
                    total += elapsed
                    receipt["attempts"].append(dict(attempt=attempt, active_s=elapsed, **result))
                    receipt["active_s"] += elapsed
                    receipt["status"] = result["status"]
                    if result["status"] != "crashed":
                        break
                receipt.update(charged_total_s=total, remaining_s=max(0., GRANT_S - total))
                atomic_json(directory / "receipt.json", receipt)
        return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--runtime-s", type=float, default=3600)
    parser.add_argument("--planned-interrupt-s", type=float)
    parser.add_argument("--retries", type=int, default=0)
    parser.add_argument("config", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    receipt = Runner(args.root).run(json.loads(args.config.read_text()), args.command,
        args.runtime_s, args.planned_interrupt_s, args.retries)
    print(json.dumps(receipt))
    return 0 if receipt["status"] in ("succeeded", "planned_interrupt", "deadline") else 1


if __name__ == "__main__":
    sys.exit(main())
