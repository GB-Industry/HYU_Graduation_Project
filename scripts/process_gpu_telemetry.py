"""Pinned, read-only NVML telemetry for the independent stable-support authority.

Only the verified 24-byte nvmlProcessInfo_t ABI and the two v3 process APIs are
supported. usedGpuMemory covers all application contexts: observations are kept
separately and combined by max, never sum. These are samples, not lifetime peaks;
an absent PID is not evidence of zero allocation.

The caller MUST keep its independent, NVML-free guardian's 3-second lease active
around initialization, sampling and shutdown. Fixed array sizes bound work and
output, NOT wall time: a ctypes C call can block and cannot safely be cancelled.
This module neither implements that guardian nor launches a timeout thread.

Integration: persist gpu_monitor_policy(uuid) in the authority, construct
NvmlProcessMonitor(pin), then sample(total_bytes, identities={pid: start},
identity_reader=stage.base.process_start). Pass {"pid": pid, "start": start} and
that sample to process_memory(). Both API statuses must be complete before the
Supervisor accepts coverage. Use close() explicitly (or a context manager);
there is deliberately no destructor that calls the driver during GC.
"""

from __future__ import annotations

import copy
import ctypes
import hashlib
import os
from pathlib import Path
import re
import stat
import time


NVML_LIBRARY_PATH = "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.580.173.02"
PROCESS_LIMIT = 4096
UINT_MAX = (1 << 32) - 1
UINT64_MAX = (1 << 64) - 1
GUARDIAN_LEASE_SECONDS = 3


class HardViolation(RuntimeError):
    """The pinned interface or a returned observation cannot be trusted."""


class ProcessInfo(ctypes.Structure):
    # No version word: the locally verified v3 API uses this 24-byte structure.
    _fields_ = [
        ("pid", ctypes.c_uint),
        ("usedGpuMemory", ctypes.c_ulonglong),
        ("gpuInstanceId", ctypes.c_uint),
        ("computeInstanceId", ctypes.c_uint),
    ]


def _fixed_policy(gpu_uuid):
    if not isinstance(gpu_uuid, str) or not re.fullmatch(
        r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", gpu_uuid
    ):
        raise HardViolation("Expected a physical GPU UUID, not an index or MIG UUID")
    return {
        "schema": "nvml_process_monitor_v1",
        "gpu_uuid": gpu_uuid,
        "apis": {
            "init": "nvmlInit_v2",
            "shutdown": "nvmlShutdown",
            "device_by_uuid": "nvmlDeviceGetHandleByUUID",
            "compute": "nvmlDeviceGetComputeRunningProcesses_v3",
            "graphics": "nvmlDeviceGetGraphicsRunningProcesses_v3",
        },
        "layout": {
            "size": 24,
            "alignment": 8,
            "offsets": {
                "pid": 0, "usedGpuMemory": 8,
                "gpuInstanceId": 16, "computeInstanceId": 20,
            },
            "types": ["uint32", "uint64", "uint32", "uint32"],
        },
        "constants": {
            "success": 0,
            "not_supported": 3,
            "insufficient_size": 7,
            "function_not_found": 13,
            "gpu_lost": 15,
            "driver_library_mismatch": 18,
            "argument_version_mismatch": 25,
            "uint_max": UINT_MAX,
            "uint64_max": UINT64_MAX,
            "process_limit": PROCESS_LIMIT,
        },
        "guardian_lease_seconds": GUARDIAN_LEASE_SECONDS,
    }


def _library_pin(path):
    """Fingerprint one regular file, rejecting replacement during hashing."""
    try:
        path = Path(path).resolve(strict=True)
        with path.open("rb") as library:
            before = os.fstat(library.fileno())
            if not stat.S_ISREG(before.st_mode):
                raise HardViolation("NVML library must be a regular file")
            digest = hashlib.file_digest(library, "sha256").hexdigest()
            after = os.fstat(library.fileno())
        fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
        metadata = {field: getattr(before, field) for field in fields}
        if any(
            {field: getattr(info, field) for field in fields} != metadata
            for info in (after, path.stat())
        ):
            raise HardViolation("NVML library changed during fingerprinting")
        return {"path": str(path), "sha256": digest, "stat": metadata}
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        raise HardViolation(f"Cannot pin NVML library: {exc}") from exc


def gpu_monitor_policy(gpu_uuid):
    """Resolve and hash the exact library without loading it or querying NVML."""
    policy = _fixed_policy(gpu_uuid)
    policy["library"] = _library_pin(NVML_LIBRARY_PATH)
    return policy


def process_start(pid):
    """Linux /proc start ticks, or None if identity is no longer readable.

    An injected reader can instead use the Supervisor's representation (a
    positive int or nonempty string). Never mix representations or coerce them.
    """
    try:
        text = Path(f"/proc/{pid}/stat").read_text(encoding="ascii")
        # comm is parenthesized and may itself contain spaces and parentheses.
        fields = text[text.rindex(")") + 1:].split()
        return int(fields[19])  # starttime is field 22; fields starts at field 3.
    except (OSError, ValueError, IndexError):
        return None


def _valid_start(value):
    return (type(value) is int and 0 < value <= UINT64_MAX) or (
        type(value) is str and bool(value) and len(value) <= 128
    )


def _read_identity(reader, pid):
    try:
        value = reader(pid)
    except OSError:
        return None
    if value is not None and not _valid_start(value):
        raise HardViolation("Identity reader must return start ticks, a string, or None")
    return value


class NvmlProcessMonitor:
    def __init__(self, pin):
        self._pin = copy.deepcopy(pin)
        self._library = None
        self._functions = {}
        self._initialized = False
        self._ready = False
        self._closed = False
        self._unavailable = None
        self._device = ctypes.c_void_p()
        self._preflight()

    def _preflight(self):
        pin = self._pin
        if type(pin) is not dict:
            raise HardViolation("Authority pin must be a dictionary")
        fixed = _fixed_policy(pin.get("gpu_uuid"))
        library = pin.get("library")
        if type(library) is not dict or type(library.get("path")) is not str:
            raise HardViolation("Missing exact NVML library pin")
        expected = {**fixed, "library": _library_pin(library["path"])}
        # Unlike ==, this also rejects bools/floats in place of integer constants.
        def same_schema(actual, wanted):
            if type(actual) is not type(wanted):
                return False
            if type(wanted) is dict:
                return actual.keys() == wanted.keys() and all(
                    same_schema(actual[key], value) for key, value in wanted.items()
                )
            if type(wanted) is list:
                return len(actual) == len(wanted) and all(
                    same_schema(a, b) for a, b in zip(actual, wanted)
                )
            return actual == wanted

        if not same_schema(pin, expected):
            raise HardViolation("Authority pin schema, library SHA/stat, or fixed ABI changed")
        layout = fixed["layout"]
        if (
            ctypes.sizeof(ctypes.c_uint) != 4
            or ctypes.sizeof(ctypes.c_ulonglong) != 8
            or ctypes.sizeof(ProcessInfo) != layout["size"]
            or ctypes.alignment(ProcessInfo) != layout["alignment"]
            or any(getattr(ProcessInfo, name).offset != offset
                   for name, offset in layout["offsets"].items())
        ):
            raise HardViolation("Host ctypes layout does not match the verified 24-byte ABI")

    def _open(self):
        if self._library is not None:
            if not self._ready and self._unavailable is None:
                raise HardViolation("Previous NVML initialization failed; close this monitor")
            return
        self._preflight()  # Constructor may precede the first sample by a long time.
        try:
            library = ctypes.CDLL(self._pin["library"]["path"])
        except OSError as exc:
            raise HardViolation(f"Cannot load pinned NVML library: {exc}") from exc
        self._library = library
        signatures = {
            "init": [],
            "shutdown": [],
            "device_by_uuid": [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)],
            "compute": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint),
                        ctypes.POINTER(ProcessInfo)],
            "graphics": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint),
                         ctypes.POINTER(ProcessInfo)],
        }
        for key, name in self._pin["apis"].items():
            function = getattr(library, name, None)
            if function is not None:
                function.argtypes = signatures[key]
                function.restype = ctypes.c_int
            self._functions[key] = function
        if any(self._functions[key] is None for key in ("init", "shutdown", "device_by_uuid")):
            self._unavailable = "missing_initialization_api"
            return
        rc = self._functions["init"]()
        if rc in (3, 13):
            self._unavailable = f"nvmlInit_v2 unavailable ({rc})"
            return
        if rc != 0:
            raise HardViolation(f"nvmlInit_v2 failed ({rc})")
        self._initialized = True
        rc = self._functions["device_by_uuid"](
            self._pin["gpu_uuid"].encode("ascii"), ctypes.byref(self._device)
        )
        if rc in (3, 13):
            self._unavailable = f"device_by_uuid unavailable ({rc})"
        elif rc != 0 or not self._device.value:
            raise HardViolation(f"GPU UUID selection failed ({rc}); no index fallback")
        else:
            self._ready = True

    def sample(self, total_bytes, identities=None, identity_reader=process_start):
        """Query each available v3 API once, using exactly 4096 slots per API.

        identities is a bounded mapping of known PID -> recorded process start.
        Only these PIDs get /proc reads. NVML itself supplies no start identity.
        A partial sample retains raw observations but is not safe for attribution.
        """
        if self._closed:
            raise HardViolation("NVML monitor is closed")
        if type(total_bytes) is not int or not 0 < total_bytes < UINT64_MAX:
            raise HardViolation("total_bytes must be a positive integer GPU capacity")
        identities = {} if identities is None else identities
        if type(identities) is not dict or len(identities) > PROCESS_LIMIT or any(
            type(pid) is not int or not 0 < pid <= UINT_MAX or not _valid_start(start)
            for pid, start in identities.items()
        ):
            raise HardViolation("Invalid or excessive process identities")
        identities = identities.copy()
        self._open()
        result = {
            "source": "nvml",
            "gpu_uuid": self._pin["gpu_uuid"],
            "status": "unavailable",
            "clock": "monotonic_ns",
            "started_ns": time.monotonic_ns(),
            "wall_time_ns": time.time_ns(),
            "query_counts": {"compute": 0, "graphics": 0},
            "apis": {},
            "processes": {},
            "identities": {
                str(pid): {"start": start, "before_start": _read_identity(identity_reader, pid)}
                for pid, start in identities.items()
            },
        }
        for context in ("compute", "graphics"):
            function = self._functions[context]
            api = {"name": self._pin["apis"][context], "status": "unavailable",
                   "return_code": None, "count": None}
            result["apis"][context] = api
            if self._unavailable is not None or not self._initialized:
                api["reason"] = self._unavailable or "not_initialized"
                continue
            if function is None:
                api["reason"] = "missing_api"
                continue
            count = ctypes.c_uint(PROCESS_LIMIT)
            rows = (ProcessInfo * PROCESS_LIMIT)()
            result["query_counts"][context] = 1
            rc = function(self._device, ctypes.byref(count), rows)
            api["return_code"] = rc
            if rc in (3, 13):
                api["reason"] = "not_supported" if rc == 3 else "function_not_found"
                continue
            if rc != 0:
                raise HardViolation(f"{context} v3 query failed ({rc}); no retry or ABI fallback")
            if count.value > PROCESS_LIMIT:
                raise HardViolation(f"{context} count exceeds fixed {PROCESS_LIMIT} capacity")
            api.update(status="complete", count=count.value)
            for row in rows[:count.value]:
                if row.pid == 0:
                    raise HardViolation("NVML returned a non-positive PID")
                if row.gpuInstanceId != UINT_MAX or row.computeInstanceId != UINT_MAX:
                    raise HardViolation("MIG instance coverage is unsupported")
                raw = row.usedGpuMemory
                used = None if raw == UINT64_MAX else raw
                if used is not None and not 0 <= used <= total_bytes:
                    raise HardViolation("NVML process bytes exceed total GPU capacity")
                process = result["processes"].setdefault(str(row.pid), {
                    "pid": row.pid, "bytes": None, "context_classes": [], "observations": [],
                })
                process["observations"].append({
                    "context_class": context, "used_gpu_memory": raw, "bytes": used,
                    "gpu_instance_id": row.gpuInstanceId,
                    "compute_instance_id": row.computeInstanceId,
                })
                if context not in process["context_classes"]:
                    process["context_classes"].append(context)
                if used is not None:
                    process["bytes"] = max(used, process["bytes"] or 0)
        for pid in identities:
            result["identities"][str(pid)]["after_start"] = _read_identity(identity_reader, pid)
        result["finished_ns"] = time.monotonic_ns()
        if all(api["status"] == "complete" for api in result["apis"].values()):
            result["status"] = "complete"
        return result

    def close(self):
        """Explicit, idempotent shutdown; never initializes the library."""
        if self._closed:
            return
        self._closed = True
        if self._initialized:
            self._initialized = False
            rc = self._functions["shutdown"]()
            if rc != 0:
                raise HardViolation(f"nvmlShutdown failed ({rc})")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def process_memory(record, sample):
    """Attribute a sample only to the same recorded PID lifetime at both ends.

    record has exactly the identity contract {"pid": int, "start": int | str};
    other record metadata is ignored. Unknown identity, exit, or PID reuse is
    unavailable, even when NVML lists that PID with a numeric memory value.
    """
    pid, start = record["pid"], record["start"]
    if type(pid) is not int or not 0 < pid <= UINT_MAX or not _valid_start(start):
        raise HardViolation("Invalid recorded process identity")
    result = {"pid": pid, "status": "unavailable", "bytes": None}
    if sample["status"] != "complete" or any(
        sample["apis"][context]["status"] != "complete"
        for context in ("compute", "graphics")
    ):
        return {**result, "reason": "incomplete_coverage"}
    identity = sample["identities"].get(str(pid))
    if identity is None:
        return {**result, "reason": "identity_not_checked"}
    if not all(type(identity[key]) is type(start) and identity[key] == start
               for key in ("start", "before_start", "after_start")):
        return {**result, "reason": "identity_changed_or_unavailable"}
    process = sample["processes"].get(str(pid))
    if process is None:
        return {**result, "status": "not_listed", "reason": "not_listed"}
    return {
        **result, **process,
        "status": "available" if process["bytes"] is not None else "unavailable",
        "reason": None if process["bytes"] is not None else "memory_not_available",
    }
