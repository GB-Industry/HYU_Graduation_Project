"""CPU-only NVML tests: CDLL entry points are ctypes-compatible Python fakes."""

import copy
import ctypes
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from scripts import process_gpu_telemetry as telemetry


GPU_UUID = "GPU-da1a0131-df5a-2381-624e-f2a2d82653ab"
MAX = telemetry.UINT_MAX


class FakeFunction:
    def __init__(self, callback):
        self.callback = callback
        self.calls = []

    def __call__(self, *args):
        self.calls.append(args)
        return self.callback(*args)


class FakeNvml:
    def __init__(self, compute=(), graphics=()):
        self.rows = {"compute": compute, "graphics": graphics}
        self.codes = {"init": 0, "device": 0, "shutdown": 0, "compute": 0, "graphics": 0}
        self.output_counts = {}
        self.events = []
        self.inputs = []
        self.nvmlInit_v2 = FakeFunction(lambda: self.codes["init"])
        self.nvmlShutdown = FakeFunction(lambda: self.codes["shutdown"])
        self.nvmlDeviceGetHandleByUUID = FakeFunction(self.device)
        self.nvmlDeviceGetComputeRunningProcesses_v3 = FakeFunction(
            lambda *args: self.query("compute", *args)
        )
        self.nvmlDeviceGetGraphicsRunningProcesses_v3 = FakeFunction(
            lambda *args: self.query("graphics", *args)
        )

    def device(self, uuid, handle):
        self.selected_uuid = uuid
        ctypes.cast(handle, ctypes.POINTER(ctypes.c_void_p))[0] = ctypes.c_void_p(123)
        return self.codes["device"]

    def query(self, context, handle, count, rows):
        self.events.append(context)
        count = ctypes.cast(count, ctypes.POINTER(ctypes.c_uint))
        self.inputs.append((context, handle.value, count[0], len(rows), ctypes.sizeof(rows)))
        for index, row in enumerate(self.rows[context]):
            rows[index] = telemetry.ProcessInfo(*row)
        count[0] = self.output_counts.get(context, len(self.rows[context]))
        return self.codes[context]


class NvmlProcessMonitorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.library = Path(self.temp.name) / "libnvidia-ml.so.580.173.02"
        self.library.write_bytes(b"CPU-only fake library content")
        path_patch = patch.object(telemetry, "NVML_LIBRARY_PATH", str(self.library))
        path_patch.start()
        self.addCleanup(path_patch.stop)
        self.fake = FakeNvml()
        # Even policy/constructor tests cannot accidentally load a real library.
        loader_patch = patch.object(telemetry.ctypes, "CDLL", return_value=self.fake)
        self.loader = loader_patch.start()
        self.addCleanup(loader_patch.stop)
        self.pin = telemetry.gpu_monitor_policy(GPU_UUID)

    def monitor(self):
        monitor = telemetry.NvmlProcessMonitor(self.pin)
        self.addCleanup(monitor.close)
        return monitor

    def test_policy_fingerprints_without_loading_or_querying(self):
        self.loader.assert_not_called()
        library = self.pin["library"]
        self.assertEqual(library["path"], str(self.library.resolve()))
        self.assertEqual(library["sha256"], hashlib.sha256(self.library.read_bytes()).hexdigest())
        self.assertEqual(library["stat"]["st_ino"], self.library.stat().st_ino)
        self.assertEqual(self.pin["constants"]["process_limit"], 4096)
        self.assertEqual(self.pin["guardian_lease_seconds"], 3)
        self.assertEqual(json.loads(json.dumps(self.pin)), self.pin)

    def test_policy_resolves_symlink_to_exact_file(self):
        link = Path(self.temp.name) / "libnvidia-ml.so.1"
        link.symlink_to(self.library)
        with patch.object(telemetry, "NVML_LIBRARY_PATH", str(link)):
            self.assertEqual(telemetry.gpu_monitor_policy(GPU_UUID), self.pin)

    def test_policy_rejects_index_mig_and_malformed_uuid(self):
        for uuid in (0, "0", "MIG-" + GPU_UUID, "GPU-incorrect", GPU_UUID + "\n"):
            with self.subTest(uuid=uuid), self.assertRaises(telemetry.HardViolation):
                telemetry.gpu_monitor_policy(uuid)
        self.loader.assert_not_called()

    def test_missing_or_nonregular_library_is_hard_failure(self):
        for path in (self.library.parent / "missing", self.library.parent):
            with self.subTest(path=path), patch.object(telemetry, "NVML_LIBRARY_PATH", str(path)):
                with self.assertRaises(telemetry.HardViolation):
                    telemetry.gpu_monitor_policy(GPU_UUID)

    def test_layout_is_exactly_24_bytes_without_version_word(self):
        self.assertEqual(ctypes.sizeof(telemetry.ProcessInfo), 24)
        self.assertEqual(ctypes.alignment(telemetry.ProcessInfo), 8)
        self.assertEqual(
            {name: getattr(telemetry.ProcessInfo, name).offset
             for name, _ in telemetry.ProcessInfo._fields_},
            {"pid": 0, "usedGpuMemory": 8, "gpuInstanceId": 16, "computeInstanceId": 20},
        )

    def test_fixed_schema_tampering_is_rejected_before_cdll(self):
        changes = [
            (("schema",), "other"), (("gpu_uuid",), "0"),
            (("apis", "compute"), "nvmlDeviceGetComputeRunningProcesses_v2"),
            (("apis", "graphics"), "nvmlDeviceGetGraphicsRunningProcesses"),
            (("layout", "size"), 32), (("layout", "alignment"), 4),
            (("layout", "offsets", "usedGpuMemory"), 4),
            (("constants", "process_limit"), 8192),
            (("constants", "success"), False),
            (("constants", "not_supported"), 3.0),
            (("guardian_lease_seconds",), 30),
            (("library", "sha256"), "0" * 64),
            (("library", "stat", "st_size"), 1),
        ]
        for keys, value in changes:
            with self.subTest(keys=keys):
                pin = copy.deepcopy(self.pin)
                target = pin
                for key in keys[:-1]:
                    target = target[key]
                target[keys[-1]] = value
                with self.assertRaises(telemetry.HardViolation):
                    telemetry.NvmlProcessMonitor(pin)
        self.loader.assert_not_called()

    def test_missing_and_extra_schema_fields_are_rejected(self):
        for pin in (None, {}, {**self.pin, "extra": True},
                    {key: value for key, value in self.pin.items() if key != "apis"}):
            with self.subTest(pin=pin), self.assertRaises(telemetry.HardViolation):
                telemetry.NvmlProcessMonitor(pin)

    def test_host_layout_mismatch_is_rejected(self):
        with patch.object(telemetry.ctypes, "alignment", return_value=4):
            with self.assertRaisesRegex(telemetry.HardViolation, "Host ctypes layout"):
                self.monitor()

    def test_constructor_is_lazy_and_copies_authority_pin(self):
        monitor = self.monitor()
        self.loader.assert_not_called()
        self.pin["apis"]["compute"] = "wrong"
        self.assertEqual(monitor.sample(1024)["status"], "complete")
        self.loader.assert_called_once_with(str(self.library))

    def test_sha_change_is_detected_even_with_same_size_and_mtime(self):
        before = self.library.stat()
        self.library.write_bytes(b"X" * before.st_size)
        os.utime(self.library, ns=(before.st_atime_ns, before.st_mtime_ns))
        # Match the changed ctime to isolate SHA validation.
        self.pin["library"]["stat"]["st_ctime_ns"] = self.library.stat().st_ctime_ns
        with self.assertRaises(telemetry.HardViolation):
            self.monitor()
        self.loader.assert_not_called()

    def test_stat_only_change_is_detected(self):
        original = self.library.stat()
        os.utime(self.library, ns=(original.st_atime_ns, original.st_mtime_ns + 1_000_000))
        with self.assertRaises(telemetry.HardViolation):
            self.monitor()

    def test_replacement_before_first_sample_is_rejected(self):
        monitor = self.monitor()
        replacement = self.library.with_suffix(".replacement")
        replacement.write_bytes(self.library.read_bytes())
        replacement.replace(self.library)
        with self.assertRaises(telemetry.HardViolation):
            monitor.sample(1024)
        self.loader.assert_not_called()

    def test_fixed_queries_uuid_signatures_and_clock(self):
        monitor = self.monitor()
        with patch.object(telemetry.time, "monotonic_ns", side_effect=[100, 150]), \
             patch.object(telemetry.time, "time_ns", return_value=12345):
            sample = monitor.sample(1024)
        self.assertEqual(sample["status"], "complete")
        self.assertEqual(sample["query_counts"], {"compute": 1, "graphics": 1})
        self.assertEqual(self.fake.selected_uuid, GPU_UUID.encode("ascii"))
        self.assertEqual(self.fake.inputs, [
            ("compute", 123, 4096, 4096, 24 * 4096),
            ("graphics", 123, 4096, 4096, 24 * 4096),
        ])
        self.assertEqual(sample["clock"], "monotonic_ns")
        self.assertEqual((sample["started_ns"], sample["finished_ns"], sample["wall_time_ns"]),
                         (100, 150, 12345))
        function = self.fake.nvmlDeviceGetComputeRunningProcesses_v3
        self.assertEqual(function.restype, ctypes.c_int)
        self.assertEqual(function.argtypes, [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint),
                                             ctypes.POINTER(telemetry.ProcessInfo)])
        self.assertEqual(json.loads(json.dumps(sample)), sample)

    def test_duplicate_pid_uses_max_and_preserves_raw_contexts(self):
        self.fake.rows = {"compute": [(42, 200, MAX, MAX), (42, 150, MAX, MAX)],
                          "graphics": [(42, 350, MAX, MAX)]}
        process = self.monitor().sample(1024)["processes"]["42"]
        self.assertEqual(process["bytes"], 350)
        self.assertEqual(process["context_classes"], ["compute", "graphics"])
        self.assertEqual([row["used_gpu_memory"] for row in process["observations"]],
                         [200, 150, 350])

    def test_sentinel_is_none_and_never_zero(self):
        self.fake.rows["graphics"] = [(42, telemetry.UINT64_MAX, MAX, MAX)]
        sample = self.monitor().sample(1024, {42: 10}, lambda pid: 10)
        self.assertIsNone(sample["processes"]["42"]["bytes"])
        observation = sample["processes"]["42"]["observations"][0]
        self.assertEqual(observation["used_gpu_memory"], telemetry.UINT64_MAX)
        self.assertIsNone(observation["bytes"])
        self.assertEqual(telemetry.process_memory({"pid": 42, "start": 10}, sample)["status"],
                         "unavailable")

    def test_available_observation_wins_over_sentinel(self):
        self.fake.rows = {"compute": [(42, telemetry.UINT64_MAX, MAX, MAX)],
                          "graphics": [(42, 256, MAX, MAX)]}
        sample = self.monitor().sample(1024, {42: 10}, lambda pid: 10)
        self.assertEqual(telemetry.process_memory({"pid": 42, "start": 10}, sample)["bytes"], 256)

    def test_numeric_zero_is_available_not_missing(self):
        self.fake.rows["compute"] = [(42, 0, MAX, MAX)]
        sample = self.monitor().sample(1024, {42: 10}, lambda pid: 10)
        memory = telemetry.process_memory({"pid": 42, "start": 10}, sample)
        self.assertEqual((memory["status"], memory["bytes"]), ("available", 0))

    def test_absent_pid_is_not_listed_not_zero(self):
        sample = self.monitor().sample(1024, {42: 10}, lambda pid: 10)
        memory = telemetry.process_memory({"pid": 42, "start": 10}, sample)
        self.assertEqual(memory["status"], "not_listed")
        self.assertIsNone(memory["bytes"])

    def test_invalid_capacity_is_rejected_without_loading(self):
        monitor = self.monitor()
        for total in (True, False, 0, -1, 1.5, "1024", telemetry.UINT64_MAX):
            with self.subTest(total=total), self.assertRaises(telemetry.HardViolation):
                monitor.sample(total)
        self.loader.assert_not_called()

    def test_invalid_process_bytes_pid_and_mig_are_rejected(self):
        monitor = self.monitor()
        for row in ((42, 1025, MAX, MAX), (0, 1, MAX, MAX),
                    (42, 1, 0, MAX), (42, 1, MAX, 0)):
            with self.subTest(row=row):
                self.fake.rows["compute"] = [row]
                with self.assertRaises(telemetry.HardViolation):
                    monitor.sample(1024)

    def test_capacity_boundary_is_valid(self):
        self.fake.rows["compute"] = [(42, 1024, MAX, MAX)]
        self.assertEqual(self.monitor().sample(1024)["processes"]["42"]["bytes"], 1024)

    def test_full_fixed_array_is_valid(self):
        self.fake.rows["graphics"] = [(pid, 1, MAX, MAX) for pid in range(1, 4097)]
        sample = self.monitor().sample(1024)
        self.assertEqual(len(sample["processes"]), 4096)
        self.assertEqual(sample["apis"]["graphics"]["count"], 4096)

    def test_insufficient_size_and_oversized_count_never_retry(self):
        for code, count in ((7, 5000), (0, 4097)):
            with self.subTest(code=code):
                self.fake.codes["compute"] = code
                self.fake.output_counts["compute"] = count
                before = len(self.fake.nvmlDeviceGetComputeRunningProcesses_v3.calls)
                with self.assertRaises(telemetry.HardViolation):
                    self.monitor().sample(1024)
                self.assertEqual(len(self.fake.nvmlDeviceGetComputeRunningProcesses_v3.calls),
                                 before + 1)

    def test_missing_process_api_is_explicitly_unavailable(self):
        del self.fake.nvmlDeviceGetGraphicsRunningProcesses_v3
        self.fake.rows["compute"] = [(42, 100, MAX, MAX)]
        sample = self.monitor().sample(1024, {42: 10}, lambda pid: 10)
        self.assertEqual(sample["status"], "unavailable")
        self.assertEqual(sample["query_counts"], {"compute": 1, "graphics": 0})
        self.assertEqual(sample["apis"]["graphics"]["reason"], "missing_api")
        memory = telemetry.process_memory({"pid": 42, "start": 10}, sample)
        self.assertEqual(memory["reason"], "incomplete_coverage")
        self.assertIsNone(memory["bytes"])

    def test_unsupported_api_keeps_other_query_but_not_attribution(self):
        for context in ("compute", "graphics"):
            for code in (3, 13):
                with self.subTest(context=context, code=code):
                    self.fake.codes.update(compute=0, graphics=0)
                    self.fake.codes[context] = code
                    sample = self.monitor().sample(1024)
                    self.assertEqual(sample["status"], "unavailable")
                    self.assertEqual(sample["query_counts"], {"compute": 1, "graphics": 1})
                    self.assertEqual(sample["apis"][context]["return_code"], code)

    def test_missing_core_api_does_not_initialize(self):
        del self.fake.nvmlShutdown
        sample = self.monitor().sample(1024)
        self.assertEqual(sample["status"], "unavailable")
        self.assertEqual(sample["query_counts"], {"compute": 0, "graphics": 0})
        self.assertEqual(len(self.fake.nvmlInit_v2.calls), 0)

    def test_unsupported_initialization_or_uuid_is_unavailable(self):
        for stage in ("init", "device"):
            for code in (3, 13):
                with self.subTest(stage=stage, code=code):
                    self.fake.codes.update(init=0, device=0)
                    self.fake.codes[stage] = code
                    sample = self.monitor().sample(1024)
                    self.assertEqual(sample["status"], "unavailable")
                    self.assertEqual(sample["query_counts"], {"compute": 0, "graphics": 0})

    def test_fatal_driver_codes_have_no_fallback_at_any_stage(self):
        for stage in ("init", "device", "compute", "graphics"):
            for code in (15, 18, 25, 999):
                with self.subTest(stage=stage, code=code):
                    self.fake.codes.update(init=0, device=0, compute=0, graphics=0)
                    self.fake.codes[stage] = code
                    with self.assertRaisesRegex(telemetry.HardViolation, str(code)):
                        self.monitor().sample(1024)

    def test_loader_failure_is_hard(self):
        self.loader.side_effect = OSError("cannot load")
        with self.assertRaisesRegex(telemetry.HardViolation, "Cannot load"):
            self.monitor().sample(1024)

    def test_failed_initialization_cannot_be_bypassed_by_later_sample(self):
        for stage in ("init", "device"):
            with self.subTest(stage=stage):
                self.fake.codes.update(init=0, device=0)
                self.fake.codes[stage] = 18
                monitor = self.monitor()
                with self.assertRaises(telemetry.HardViolation):
                    monitor.sample(1024)
                self.fake.codes[stage] = 0
                with self.assertRaisesRegex(telemetry.HardViolation, "Previous NVML initialization"):
                    monitor.sample(1024)
        self.assertEqual(self.fake.inputs, [])

    def test_known_identities_bracket_queries_only(self):
        self.fake.rows["graphics"] = [(99, 100, MAX, MAX), (42, 250, MAX, MAX)]
        def reader(pid):
            self.fake.events.append(("identity", pid))
            return 10

        sample = self.monitor().sample(1024, {42: 10}, reader)
        self.assertEqual(self.fake.events,
                         [("identity", 42), "compute", "graphics", ("identity", 42)])
        self.assertEqual(telemetry.process_memory({"pid": 42, "start": 10}, sample)["bytes"], 250)
        self.assertEqual(telemetry.process_memory({"pid": 99, "start": 10}, sample)["reason"],
                         "identity_not_checked")

    def test_pid_reuse_exit_or_unreadable_identity_never_attributed(self):
        self.fake.rows["compute"] = [(42, 100, MAX, MAX)]
        for before, after in ((10, 11), (11, 11), (10, None), (None, 10), (None, None)):
            with self.subTest(before=before, after=after):
                sample = self.monitor().sample(1024, {42: 10}, Mock(side_effect=[before, after]))
                memory = telemetry.process_memory({"pid": 42, "start": 10}, sample)
                self.assertEqual(memory["status"], "unavailable")
                self.assertIsNone(memory["bytes"])

    def test_same_pid_different_record_start_is_not_attributed(self):
        self.fake.rows["compute"] = [(42, 100, MAX, MAX)]
        sample = self.monitor().sample(1024, {42: 10}, lambda pid: 10)
        self.assertIsNone(telemetry.process_memory({"pid": 42, "start": 11}, sample)["bytes"])

    def test_string_start_representation_is_preserved_without_coercion(self):
        self.fake.rows["compute"] = [(42, 100, MAX, MAX)]
        sample = self.monitor().sample(1024, {42: "10"}, lambda pid: "10")
        self.assertEqual(telemetry.process_memory({"pid": 42, "start": "10"}, sample)["bytes"], 100)
        self.assertIsNone(telemetry.process_memory({"pid": 42, "start": 10}, sample)["bytes"])

    def test_identity_os_error_is_unavailable(self):
        sample = self.monitor().sample(1024, {42: 10}, Mock(side_effect=ProcessLookupError))
        self.assertIsNone(sample["identities"]["42"]["before_start"])
        self.assertIsNone(telemetry.process_memory({"pid": 42, "start": 10}, sample)["bytes"])

    def test_invalid_and_excessive_identities_are_rejected(self):
        monitor = self.monitor()
        for identities in ({0: 10}, {True: 10}, {"42": 10}, {42: None}, {42: False},
                           {42: ""}, {42: "x" * 129}, {42: telemetry.UINT64_MAX + 1},
                           [], {pid: 10 for pid in range(1, 4098)}):
            with self.subTest(size=len(identities)), self.assertRaises(telemetry.HardViolation):
                monitor.sample(1024, identities)
        self.loader.assert_not_called()

    def test_invalid_identity_reader_response_is_hard(self):
        monitor = self.monitor()
        for start in (False, 0, -1, 1.5, [], "", "x" * 129, telemetry.UINT64_MAX + 1):
            with self.subTest(start=start), self.assertRaises(telemetry.HardViolation):
                monitor.sample(1024, {42: 10}, Mock(return_value=start))
        self.assertEqual(self.fake.inputs, [])

    def test_default_reader_parses_proc_stat_without_backend_import(self):
        fields = ["S"] + ["0"] * 18 + ["123456"] + ["0"] * 5
        with patch.object(Path, "read_text", return_value="42 (name with ) spaces) " + " ".join(fields)):
            self.assertEqual(telemetry.process_start(42), 123456)
        with patch.object(Path, "read_text", side_effect=FileNotFoundError):
            self.assertIsNone(telemetry.process_start(42))
        with patch.object(Path, "read_text", return_value="malformed"):
            self.assertIsNone(telemetry.process_start(42))

    def test_repeated_samples_do_not_claim_lifetime_peaks(self):
        monitor = self.monitor()
        self.fake.rows["compute"] = [(42, 900, MAX, MAX)]
        self.assertEqual(monitor.sample(1024)["processes"]["42"]["bytes"], 900)
        self.fake.rows["compute"] = [(42, 20, MAX, MAX)]
        self.assertEqual(monitor.sample(1024)["processes"]["42"]["bytes"], 20)
        self.assertEqual(len(self.fake.nvmlInit_v2.calls), 1)

    def test_close_is_lazy_idempotent_and_disallows_sampling(self):
        monitor = self.monitor()
        monitor.close()
        monitor.close()
        self.loader.assert_not_called()
        with self.assertRaises(telemetry.HardViolation):
            monitor.sample(1024)
        self.assertNotIn("__del__", telemetry.NvmlProcessMonitor.__dict__)

    def test_context_manager_shuts_down_exactly_once(self):
        with self.monitor() as monitor:
            monitor.sample(1024)
        monitor.close()
        self.assertEqual(len(self.fake.nvmlShutdown.calls), 1)

    def test_shutdown_error_is_hard_and_not_retried(self):
        monitor = self.monitor()
        monitor.sample(1024)
        self.fake.codes["shutdown"] = 15
        with self.assertRaisesRegex(telemetry.HardViolation, "nvmlShutdown failed"):
            monitor.close()
        monitor.close()
        self.assertEqual(len(self.fake.nvmlShutdown.calls), 1)


if __name__ == "__main__":
    unittest.main()
