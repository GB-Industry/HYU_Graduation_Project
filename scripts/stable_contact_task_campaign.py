#!/usr/bin/env python3
"""One independent traced campaign; never adopts a historical account."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from scripts import contact_task_campaign as contact
from scripts.process_supervision import ProcessSupervisionMixin
from scripts.process_gpu_telemetry import NvmlProcessMonitor, gpu_monitor_policy, process_memory

long, stage = contact.long, contact.stage
AUTH_ID = "macro2-stable-contact-support-v3"
AUTH = ROOT / "configs/macro2_stable_contact_support_authorization_v3.json"
RUNS = ROOT / "outputs/macro2-stable-contact-support-v3"
SCRIPT = Path(__file__).resolve()
QUOTA_CONTRACT, QUOTA_VERSION = contact.QUOTA_CONTRACT, contact.QUOTA_VERSION
QUOTA_FORMULA = contact.QUOTA_FORMULA
CONFIG_DEFAULTS = contact.CONFIG_DEFAULTS
OBSERVATION_CONTRACT = contact.OBSERVATION_CONTRACT
RESOURCE_AUTHORITY = contact.RESOURCE_AUTHORITY


class Supervisor(ProcessSupervisionMixin, contact.Supervisor):
    authorization_id = AUTH_ID
    canonical_authorization = AUTH
    canonical_directory = RUNS
    worker_script = SCRIPT
    worker_module = "scripts.stable_contact_task_worker"

    def __init__(self, directory=None, authorization=None):
        rules = stage.read_json(self.canonical_authorization if authorization is None else authorization)
        if (rules.get("authorization_id") != AUTH_ID or rules.get("worker_module") != self.worker_module
                or rules.get("quota_contract") != QUOTA_CONTRACT
                or type(rules.get("quota_version")) is not int or rules["quota_version"] != QUOTA_VERSION):
            raise ValueError("Require exact stable-contact authority/module/frozen quota")
        for key, value in (("quota_formula", QUOTA_FORMULA), ("config_defaults", CONFIG_DEFAULTS),
                ("observation_contract", OBSERVATION_CONTRACT)):
            if json.dumps(rules.get(key), sort_keys=True) != json.dumps(value, sort_keys=True):
                raise ValueError("Require exact stable-contact " + key)
        for key, value in RESOURCE_AUTHORITY.items():
            if key not in rules or type(rules[key]) is not type(value) or rules[key] != value:
                raise ValueError("Require unchanged stable-contact resource authority: " + key)
        self.initialize_process_supervision(rules)
        self._nvml = self._process_gpu_sample = None
        if not rules.get("unit_test_only"):
            pin = rules.get("gpu_monitor", {})
            if pin != gpu_monitor_policy(pin.get("gpu_uuid")):
                raise ValueError("Require exact UUID/library/ABI-bound process GPU monitoring")
        # Skip the historical constructors' hard-coded authority identities.
        long.Supervisor.__init__(self, directory, authorization)

    def worker_environment(self, job, env):
        env = super().worker_environment(job, env)
        temporary = Path(job["output"]) / "compiler-tmp"
        temporary.mkdir(mode=0o700)
        env["TMPDIR"] = str(temporary)
        return env

    def process_gpu_memory(self, record):
        sample = self._process_gpu_sample
        if sample is None or stage.base.clock() - sample["at_clock"] > 3:
            return dict(status="unavailable", bytes=None, reason="No fresh complete per-PID GPU sample")
        return process_memory(dict(pid=record["pid"], start=str(record["process_start"])), sample)

    def graphics(self, job):
        result = super().graphics(job)
        if self._nvml is None:
            self._nvml = NvmlProcessMonitor(self.rules["gpu_monitor"])
        state = self._state(job)
        records = state["records"]
        try:
            sample = self._nvml.sample(result[1], identities={pid: str(r["process_start"]) for pid, r in records.items()},
                identity_reader=lambda pid: str(stage.base.process_start(pid)))
        except Exception as exc:
            raise stage.HardViolation("Per-PID GPU monitoring failed: " + str(exc)) from exc
        if sample["status"] != "complete":
            raise stage.HardViolation("Incomplete compute/graphics process GPU coverage")
        sample["at_clock"] = stage.base.clock()
        self._process_gpu_sample = sample
        for record in records.values():
            record["gpu_memory"] = self.process_gpu_memory(record)
        self.monitor_context["per_pid_gpu_memory"] = "complete_NVML_compute_and_graphics_identity_bound"
        self._graphics_sample["process_gpu_memory"] = sample
        if sample["at_clock"] - state.get("last_gpu_event", -float("inf")) >= 5:
            self._event(job, dict(kind="process_gpu_sample", evidence=sample))
            state["last_gpu_event"] = sample["at_clock"]
        return result


def main(argv=None):
    return stage.main(argv, supervisor_type=Supervisor)


if __name__ == "__main__":
    raise SystemExit(main())
