"""Real v3 lifecycle/ptrace tests with CPU-only /tmp/opencode accounts.

Run: .venv/bin/python -B tests/test_stable_contact_task_campaign.py
The unittest process is the pinned launcher. Only its unit_test_only authority
allows the fixed CPU worker below; the guardian is the unmodified campaign CLI.
No physical dispatch, historical account, GPU query, or rendering is exercised.
"""
import argparse
import builtins
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
IMPORT, CONNECT = builtins.__import__, sqlite3.connect
SCRIPT = str(Path(__file__).resolve())
PYTHON = str(Path(sys.executable).absolute())
SLEEP = str(Path("/usr/bin/sleep").resolve())
ZERO = dict(episodes=0, evaluation=0, teacher=0, policy_decisions=0,
    native_intervals=0, optimizer_updates=0)
CONTACTS = dict(LEFT_HAND="left_hand", RIGHT_HAND="right_hand",
    LEFT_FOOT="left_foot", RIGHT_FOOT="right_foot")
REST = dict(schema="contact_task_v1", id="synthetic-rest", operation="rest",
    moving_limb=None, target_hold=None, source_contacts=CONTACTS,
    required_during=list(CONTACTS), desired_after=CONTACTS, desired_force_ratio=1.,
    stable_window_s=1., target_tolerance_m=.01, target_landing_required=False)


def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name.split(".")[0] in {"mujoco", "jax", "jaxlib", "warp", "torch", "optax",
            "boulder_v1", "OpenGL", "glfw", "imageio_ffmpeg"}:
        raise AssertionError("CPU supervision test cannot import a backend: " + name)
    return IMPORT(name, globals, locals, fromlist, level)


with patch.object(builtins, "__import__", side_effect=guarded_import):
    from scripts import stable_contact_task_campaign as campaign
    from scripts import process_supervision as process

stage, long = campaign.stage, campaign.long


def temporary_connect(database, *args, **kwargs):
    name = os.fspath(database)
    if not name.startswith(("/tmp/opencode/", "file:///tmp/opencode/")):
        raise AssertionError("Only synthetic SQL is allowed: " + name)
    return CONNECT(database, *args, **kwargs)


@contextmanager
def fixture_sources(root):
    # Only the source input is synthetic; reserve still builds/seals the ZIP.
    def inventory():
        return {"synthetic.py": stage.base.sha(root / "synthetic.py")}
    with patch.object(stage, "source_inventory", side_effect=inventory), \
            patch.object(long, "ROOT", root), \
            patch.object(sqlite3, "connect", side_effect=temporary_connect):
        yield


def make_rules(sentinel, case="success"):
    own = process.process_identity(os.getpid())

    def rule(argv, phases=None):
        return dict(modes=list(stage.MODES), phases=phases or list(process.PHASES), argv=argv)

    tools = dict(
        launcher=process.tool_pin(own["exe"], "launcher", [rule(own["cmdline"])]),
        worker=process.tool_pin(PYTHON, "worker", [rule([PYTHON, "-B", SCRIPT, "--cpu-worker",
            "{request}", "--directory", "{directory}", "--authorization", "{authorization}"])]),
        guardian=process.tool_pin(PYTHON, "guardian", [rule([PYTHON, "-B", str(campaign.SCRIPT),
            "--watch", "{job}", "--directory", "{directory}", "--authorization", "{authorization}",
            "--owned", "{owned}"])]),
        tracer=process.tool_pin("/usr/bin/strace", "tracer"),
        compiler=process.tool_pin(SLEEP, "compiler", [rule([SLEEP, "0.6"], ["compile"])]))
    environment = dict(process.ENVIRONMENT, PATH="/usr/bin:/bin",
        CUDA_ROOT=str(ROOT / ".venv/lib/python3.12/site-packages/nvidia/cuda_nvcc"),
        TF_CPP_MIN_LOG_LEVEL="0", TF_CPP_MAX_VLOG_LEVEL="0", TF_CPP_VMODULE="")
    return deepcopy(campaign.RESOURCE_AUTHORITY | dict(
        authorization_id=campaign.AUTH_ID, worker_module=campaign.Supervisor.worker_module,
        quota_contract=campaign.QUOTA_CONTRACT, quota_version=campaign.QUOTA_VERSION,
        quota_formula=campaign.QUOTA_FORMULA, config_defaults=campaign.CONFIG_DEFAULTS,
        observation_contract=campaign.OBSERVATION_CONTRACT,
        supervision_policy=process.supervision_policy(tools, environment),
        unit_test_only=True, cpu_fixture_case=case,
        approval=dict(by="user", approved=True, evidence="Synthetic CPU test, not production authority"),
        native_authorized=True, gpu_physics_authorized=True, training_authorized=True,
        bc_authorized=False, cloud_authorized=False, push_authorized=False, merge_authorized=False,
        cost_usd=0, old_account_sha256={str(sentinel): stage.base.sha(sentinel)}))


def cpu_worker(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-worker", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--authorization", type=Path, required=True)
    args = parser.parse_args(argv)
    rules = stage.read_json(args.authorization)
    if (rules.get("unit_test_only") is not True or
            not all(p.is_relative_to("/tmp/opencode") and p == p.resolve()
                for p in (args.directory, args.authorization, args.cpu_worker))):
        raise AssertionError("CPU worker requires an explicit canonical temporary test authority")
    with fixture_sources(args.authorization.parent):
        supervisor = campaign.Supervisor(args.directory, args.authorization)
        job = stage.read_json(args.cpu_worker)
        if args.cpu_worker != args.directory / job["id"] / "request.json":
            raise AssertionError("Noncanonical CPU fixture request")
        budget = stage.prove_worker(job, supervisor)
        output = Path(job["output"])
        stage.write_json(output / "cpu-proof.json", dict(pid=os.getpid(), actual_resources=budget.actual,
            environment={k: os.environ.get(k) for k in supervisor.process_policy["environment"]},
            tmpdir=os.environ.get("TMPDIR")))
        supervisor.phase(job, "compile")
        case = rules["cpu_fixture_case"]
        if case == "serial":
            for _ in range(3):
                budget.check()
                child = os.posix_spawn(SLEEP, [SLEEP, "0.6"], os.environ)
                _, status, _ = os.wait4(child, 0)
                if os.waitstatus_to_exitcode(status) != 0:
                    raise AssertionError("Known CPU helper failed")
        elif case in ("unknown", "overlap"):
            executable = "/usr/bin/true" if case == "unknown" else SLEEP
            command = [executable] if case == "unknown" else [SLEEP, "0.6"]
            children = [os.posix_spawn(executable, command, os.environ)]
            if case == "overlap":
                children.append(os.posix_spawn(executable, command, os.environ))
            for child in children:
                os.wait4(child, 0)
            # Give native reconciliation time even for a child missed by /proc.
            until = time.monotonic() + 2
            while time.monotonic() < until:
                budget.check()
                time.sleep(.02)
            raise AssertionError("Forbidden CPU process tree was not stopped")
        elif case == "stale":
            live = supervisor.get(job["id"])
            os.kill(live["watchdog_pid"], signal.SIGSTOP)
            stage.write_json(output / "stalled-guardian.json", dict(
                pid=live["watchdog_pid"], process_start=live["watchdog_start"],
                alive=stage.base.alive(live["watchdog_pid"], live["watchdog_start"]),
                lease=stage.read_json(output / "completed-sample.json"), clock=process.clock()))
            while True:
                budget.check()
                time.sleep(.02)
        elif case != "success":
            raise AssertionError("Unknown CPU fixture case")
        supervisor.phase(job, "run")
        import numpy as np
        checkpoint = output / "checkpoint-cpu"
        checkpoint.mkdir(mode=0o700)
        with (checkpoint / "state.npz").open("xb") as stream:
            np.savez(stream, weights=np.arange(6, dtype=np.float64).reshape(2, 3),
                step=np.asarray(0, dtype=np.int64))
        stage.write_json(checkpoint / "manifest.json", dict(schema="synthetic_numeric_checkpoint_v1",
            cpu_only=True, state_sha256=stage.base.sha(checkpoint / "state.npz")))
        budget.check()
        stage.write_json(output / "result.json", dict(schema="stage1_result_v1", complete=True,
            actual_resources=budget.actual, final_checkpoint=checkpoint.name, cpu_only=True))
        supervisor.phase(job, "cleanup")
    return 0


class StableContactCampaignTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="stable-campaign-", dir="/tmp/opencode")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.sentinel = self.root / "inert-history.bin"
        self.sentinel.write_bytes(b"Inert hash-only sentinel; not an account or executable.\n")
        self.source = self.root / "synthetic.py"
        self.source.write_bytes(b"# Synthetic source data, never imported or executed.\n")
        self.auth, self.directory = self.root / "authorization.json", self.root / "runs"
        self.rules = make_rules(self.sentinel)
        stage.write_json(self.auth, self.rules, readonly=True)
        self.enterContext(patch.object(builtins, "__import__", side_effect=guarded_import))
        self.enterContext(fixture_sources(self.root))
        self.s = campaign.Supervisor(self.directory, self.auth)

    def reserve(self, **config):
        return self.s.reserve(dict(operation="author", updates=0) | config, 30)

    def run_cpu(self, case):
        # Publish a fresh immutable authority before creating its synthetic account.
        if case != "success":
            self.auth = self.root / (case + "-authorization.json")
            self.rules = make_rules(self.sentinel, case)
            stage.write_json(self.auth, self.rules, readonly=True)
            self.s = campaign.Supervisor(self.directory, self.auth)
        job = self.reserve()
        output = Path(job["output"])
        command = [PYTHON, "-B", SCRIPT, "--cpu-worker", str(output / "request.json"),
            "--directory", str(self.directory), "--authorization", str(self.auth)]
        self.assertTrue(self.s.rules["unit_test_only"])
        self.assertNotEqual(command, self.s.command(job))
        result = self.s.execute(job, command)
        log = (output / "worker.log").read_text(encoding="ascii", errors="replace")
        self.assertEqual(stage.read_json(output / "supervisor.json"), result, log)
        self.assertEqual(self.s.get(job["id"]), result, log)
        self.assertFalse(self.s.members(result, exhaustive=True), log)
        for pid_key, start_key in (("pid", "process_start"), ("watchdog_pid", "watchdog_start")):
            self.assertFalse(stage.base.alive(result[pid_key], result[start_key]), log)
        self.assertEqual(stage.base.sha(self.sentinel), self.rules["old_account_sha256"][str(self.sentinel)])
        self.assertEqual(self.auth.stat().st_mode & 0o777, 0o400)
        events = [json.loads(line) for path in output.glob("process-events-*.jsonl")
            for line in path.read_text(encoding="ascii").splitlines()]
        finals = [stage.read_json(path) for path in output.glob("process-cleanup-*.json")]
        self.assertTrue(finals, log)
        self.assertTrue((output / "cpu-proof.json").exists(), log + repr(result))
        self.assertTrue(any(e["kind"] == "native_trace_attached" for e in events), log)
        for event in events:
            if event["kind"] == "native_trace_attached":
                self.assertFalse(stage.base.alive(event["tracer_pid"], event["tracer_start"]), log)
        for final in finals:
            for record in final["records"]:
                if record.get("classification") not in ("launcher",):
                    self.assertFalse(stage.base.alive(record["pid"], record["process_start"]), log)
        self.assertTrue(list(output.glob("process-trace.*")), log)
        proof = stage.read_json(output / "trace-permission.json")
        self.assertEqual(proof["schema"], process.VERSION)
        for key in ("pid", "process_start", "owner_pid", "owner_start", "watchdog_pid", "watchdog_start"):
            self.assertEqual(proof[key], result[key], log)
        return result, events, finals, log

    def assert_stopped(self, result, pattern, log):
        self.assertIn(result["state"], ("failed", "uncertain"), log)
        self.assertTrue(result["details"]["hard_limit"], log)
        reason = stage.stop_reason(self.directory)
        self.assertIsNotNone(reason, log)
        self.assertRegex(reason, pattern, log)
        self.assertEqual(self.s.status()["halt_reason"], reason)
        self.assertGreater(result["charged_runtime_s"], 0)
        if result["state"] == "uncertain":
            self.assertGreaterEqual(result["charged_runtime_s"], result["runtime_cap_s"])

    def test_new_identity_inherits_real_lifecycle_without_old_constructor_adoption(self):
        self.assertEqual(campaign.AUTH_ID, "macro2-stable-contact-support-v3")
        self.assertEqual(campaign.AUTH, ROOT / "configs/macro2_stable_contact_support_authorization_v3.json")
        self.assertEqual(campaign.RUNS, ROOT / "outputs/macro2-stable-contact-support-v3")
        self.assertEqual(campaign.Supervisor.__bases__, (process.ProcessSupervisionMixin, campaign.contact.Supervisor))
        with patch.object(campaign.contact.Supervisor, "__init__", side_effect=AssertionError("No legacy identity")):
            supervisor = campaign.Supervisor(self.directory, self.auth)
        for name in ("execute", "close"):
            self.assertIs(getattr(type(supervisor), name), getattr(stage.Supervisor, name))
        for name in ("watch", "cleanup", "usage", "prepare_worker", "supervision_check", "supervision_sample"):
            self.assertIs(getattr(type(supervisor), name), getattr(process.ProcessSupervisionMixin, name))
        self.assertIs(type(supervisor).reserve, campaign.contact.Supervisor.reserve)
        self.assertFalse(self.directory.exists())

    def test_authority_types_and_frozen_contracts_rejected_before_account_inspection(self):
        invalid = [(key, value) for key, expected in campaign.RESOURCE_AUTHORITY.items()
            for value in ("missing", True, str(expected), expected + 1 if type(expected) is int else 1)]
        invalid += [("authorization_id", campaign.contact.AUTH_ID), ("worker_module", "scripts.contact_task_worker"),
            ("quota_contract", "old"), ("quota_version", True), ("quota_version", 1.),
            ("quota_version", 2), ("quota_formula", {}), ("config_defaults", {}),
            ("observation_contract", dict(campaign.OBSERVATION_CONTRACT, size=628)),
            ("approval", dict(by="user", approved=False)), ("bc_authorized", True)]
        for index, (key, value) in enumerate(invalid):
            rules = deepcopy(self.rules)
            if value == "missing":
                rules.pop(key)
            else:
                rules[key] = value
            path = self.root / f"bad-{index}.json"
            stage.write_json(path, rules, readonly=True)
            # Missing native_episode_starts currently raises KeyError, but must
            # still reject before inspecting or adopting any account.
            with self.subTest(key=key, value=value), \
                    patch.object(stage.Supervisor, "_account", side_effect=AssertionError("No account inspection")), \
                    self.assertRaises((ValueError, KeyError)):
                campaign.Supervisor(self.directory, path)
        self.assertFalse(self.directory.exists())

    def test_policy_version_bounds_environment_and_executable_pins_fail_closed(self):
        for index, (key, value) in enumerate((("version", "old"), ("max_application_processes", 3),
                ("startup_s", 15.), ("freshness_s", 4), ("environment", {}))):
            rules = deepcopy(self.rules)
            rules["supervision_policy"][key] = value
            path = self.root / f"bad-policy-{index}.json"
            stage.write_json(path, rules, readonly=True)
            with self.subTest(key=key), self.assertRaises(ValueError):
                campaign.Supervisor(self.directory, path)
        rules = deepcopy(self.rules)
        rules["supervision_policy"]["tools"]["worker"]["sha256"] = "0" * 64
        path = self.root / "changed-tool.json"
        stage.write_json(path, rules, readonly=True)
        with self.assertRaisesRegex(stage.HardViolation, "preflight"):
            campaign.Supervisor(self.directory, path)
        self.assertFalse(self.directory.exists())

    def test_all_frozen_quotas_and_explicit_defaults_are_local_and_idempotent(self):
        expected = {"pose_opt": ZERO | dict(optimizer_updates=32),
            "gpu_validate": ZERO | dict(policy_decisions=8192),
            "gpu_train": ZERO | dict(policy_decisions=2024, optimizer_updates=128),
            "gpu_eval": ZERO | dict(policy_decisions=2048),
            "native_qual": ZERO | dict(episodes=1, native_intervals=30000, policy_decisions=256),
            "video_export": ZERO}
        with patch.object(long.Supervisor, "quota", side_effect=AssertionError("No legacy quota")):
            for mode in stage.MODES:
                config = dict(mode=mode, task_list=[REST])
                if mode == "gpu_eval":
                    config.update(checkpoint_job="a" * 32, checkpoint="checkpoint-1", repeats=32)
                normalized = self.s.validate_config(config)
                self.assertEqual(self.s.validate_config(normalized), normalized)
                self.assertEqual(self.s.quota(normalized), expected[mode])
                self.assertEqual((normalized["quota_contract"], normalized["quota_version"]),
                    (campaign.QUOTA_CONTRACT, campaign.QUOTA_VERSION))
                for key, value in campaign.CONFIG_DEFAULTS.items():
                    if key != "task_list":
                        self.assertIs(type(normalized[key]), type(value))
                        self.assertEqual(normalized[key], value)
                for key in ("quota_contract", "quota_version"):
                    with self.assertRaises(ValueError):
                        self.s.quota({k: v for k, v in normalized.items() if k != key})
        self.assertFalse(self.directory.exists())

    def test_invalid_config_never_reserves_or_launches(self):
        invalid = [dict(quota_version=True), dict(quota_version=2), dict(quota_contract="old"),
            dict(operation="train"), dict(mode="gpu_validate"), dict(updates=True), dict(updates=65),
            dict(nworld=33), dict(controller="arbitrary"), dict(task_goal="unload"),
            dict(task_list=[]), dict(prior_job="../old"), dict(prior_checkpoint="checkpoint-1"),
            dict(worker_module="arbitrary"), dict(command=["/usr/bin/true"])]
        with patch.object(subprocess, "Popen", side_effect=AssertionError("No invalid launch")):
            for config in invalid:
                with self.subTest(config=config), self.assertRaises(ValueError):
                    self.s.reserve(config, 30)
        self.assertFalse(self.directory.exists())

    def test_reserve_builds_actual_source_zip_and_pins_canonical_commands(self):
        job = self.reserve()
        output = Path(job["output"])
        self.assertEqual(stage.read_json(output / "request.json"), job)
        manifest = stage.read_json(output / "sourcezip.json")
        self.assertEqual(manifest["sha256"], stage.base.sha(output / "source.zip"))
        self.assertEqual(manifest["sources"], job["sources"])
        with zipfile.ZipFile(output / "source.zip") as archive:
            self.assertEqual(archive.namelist(), ["synthetic.py"])
            self.assertEqual(archive.read("synthetic.py"), self.source.read_bytes())
        self.assertEqual(job["fingerprint"], hashlib.sha256(json.dumps(
            dict(config=job["config"], sources=job["sources"]), sort_keys=True).encode()).hexdigest())
        self.assertEqual(self.s.command(job), [str(stage.RUNTIME), "-B", str(campaign.SCRIPT),
            "--worker", str(output / "request.json")])
        own = process.process_identity(os.getpid())
        live = job | dict(pid=123, process_start=1., started_clock=1., owner_pid=os.getpid(),
            owner_start=own["process_start"])
        self.s._known[job["id"]] = live
        guardian = self.s.watcher_command(job["id"])
        pin = self.s.process_policy["tools"]["guardian"]
        self.assertTrue(self.s._argv(pin["rules"][0]["argv"], guardian, live))
        self.assertEqual(guardian[:3], [PYTHON, "-B", str(campaign.SCRIPT)])
        self.assertEqual(json.loads(guardian[-1]), {key: live[key] for key in (
            "id", "pid", "process_start", "started_clock", "owner_pid", "owner_start", "boot_id", "runtime_cap_s", "output")})
        self.s.cancel(job["id"])

    def test_real_cli_success_seals_numeric_checkpoint_zero_counters_and_runtime(self):
        result, events, finals, log = self.run_cpu("success")
        self.assertEqual(result["state"], "succeeded", repr(result) + log)
        self.assertFalse(result["details"]["hard_limit"], log)
        self.assertIsNone(stage.stop_reason(self.directory), log)
        self.assertEqual(result["details"]["actual_resources"], ZERO)
        self.assertGreater(result["charged_runtime_s"], 0)
        self.assertLess(result["charged_runtime_s"], result["runtime_cap_s"])
        status = self.s.status()
        self.assertEqual(status["open_reserved_runtime_s"], 0)
        self.assertEqual(status["completed_runtime_s"], result["charged_runtime_s"])
        output = Path(result["output"])
        proof = stage.read_json(output / "cpu-proof.json")
        self.assertEqual(proof["environment"], self.s.process_policy["environment"])
        self.assertEqual(proof["tmpdir"], str(output / "compiler-tmp"))
        files = result["details"]["files"]
        for name in ("source.zip", "sourcezip.json", "trace-permission.json", "completed-sample.json",
                "checkpoint-cpu/manifest.json", "checkpoint-cpu/state.npz", "result.json"):
            self.assertEqual(files[name], stage.base.sha(output / name))
        import numpy as np
        with np.load(output / "checkpoint-cpu/state.npz", allow_pickle=False) as checkpoint:
            self.assertEqual(set(checkpoint.files), {"weights", "step"})
            for name in checkpoint.files:
                self.assertIn(checkpoint[name].dtype.kind, "fiu")
                self.assertTrue(np.isfinite(checkpoint[name]).all())
            self.assertEqual(checkpoint["weights"].tolist(), [[0., 1., 2.], [3., 4., 5.]])
        self.assertTrue(all(value["verified"] for value in finals), repr(finals))
        snapshots = [e for e in events if e["kind"] == "snapshot"]
        self.assertTrue(snapshots, log)
        for snapshot in snapshots:
            self.assertEqual(snapshot["total_rss_bytes"], sum(r["rss_bytes"] for r in snapshot["records"]))
            records = {r["classification"]: r for r in snapshot["records"]}
            self.assertTrue({"launcher", "worker", "guardian", "tracer"} <= set(records))
            self.assertGreater(records["tracer"]["rss_bytes"], 0)
            self.assertIsNone(records["guardian"]["token"])
            self.assertIsNone(records["tracer"]["token"])
            self.assertEqual(records["worker"]["token"], result["id"])
        with self.assertRaises(RuntimeError):
            self.s.execute(result)

    def test_real_cli_serial_known_children_accepted_and_resource_accounted(self):
        result, events, finals, log = self.run_cpu("serial")
        self.assertEqual(result["state"], "succeeded", repr(result) + log)
        self.assertTrue(all(value["verified"] for value in finals), repr(finals))
        final = next(value for value in finals if value["observer_pid"] == os.getpid())
        nodes = [n for n in final["native_nodes"] if n["pid"] != result["pid"] and not n["thread"]]
        self.assertEqual(len(nodes), 3, repr(final))
        self.assertEqual(final["native_resource_coverage"]["tool_exec_count"], 3)
        self.assertEqual(set(final["native_resource_coverage"]["descendant_pids"]), {n["pid"] for n in nodes})
        records = {r["pid"]: r for r in final["records"]}
        for node in nodes:
            self.assertEqual(node["classification"], "compiler")
            self.assertIn(node["identity_status"], ("proc_verified", "native_lifetime_verified"))
            self.assertTrue(node["exited"])
            self.assertEqual(node["execs"][-1]["argv"], [SLEEP, "0.6"])
            self.assertEqual(node["wait4_rusage"]["status"], "available")
            self.assertGreaterEqual(node["wait4_rusage"]["cpu_user_s"], 0)
            self.assertGreaterEqual(node["wait4_rusage"]["cpu_system_s"], 0)
            # strace may abbreviate ru_maxrss; absence is unknown, not zero.
            if node["wait4_rusage"]["max_rss_bytes"] is not None:
                self.assertGreaterEqual(node["wait4_rusage"]["max_rss_bytes"], 0)
            if node["identity_status"] == "proc_verified":
                self.assertGreater(records[node["pid"]]["rss_bytes"], 0)
                self.assertIn("exit_clock_bounds", records[node["pid"]])
            else:
                self.assertEqual(node["resource_observation"]["rss_status"], "not_sampled")
                self.assertIsNone(node["resource_observation"]["rss_bytes"])
        self.assertTrue(any(e["kind"] == "snapshot" and any(r["classification"] == "compiler"
            for r in e["records"]) for e in events), log)

    def test_real_cli_unknown_child_below_cap_stops_and_STOP_cannot_clear(self):
        result, events, _, log = self.run_cpu("unknown")
        self.assert_stopped(result, "Unknown native exec|Unknown helper identity|Worker died from a signal", log)
        execs = [e["evidence"] for e in events if e["kind"] == "native" and e["evidence"]["kind"] == "exec"]
        # Guardian capture and launcher closeout both retain the same evidence.
        self.assertEqual({e["exe"] for e in execs}, {"/usr/bin/true"}, log)
        self.assertEqual(len({e["pid"] for e in execs}), 1, log)
        self.assertNotIn("overlapping helpers", stage.stop_reason(self.directory))
        path = self.directory / "STOP.json"
        first = path.read_bytes()
        restarted = campaign.Supervisor(self.directory, self.auth)
        restarted.record_hard_stop(result["id"], "Later STOP must not replace the first")
        with self.assertRaisesRegex(RuntimeError, "halted"):
            restarted.reserve({}, 30)
        with self.assertRaisesRegex(RuntimeError, "no recovery"):
            restarted.recover()
        if result["state"] == "uncertain":
            with self.assertRaisesRegex(RuntimeError, "uncertain"):
                restarted.finish()
        else:
            self.assertEqual(restarted.finish(), stage.stop_reason(self.directory))
        self.assertEqual(path.read_bytes(), first)
        self.assertEqual(path.stat().st_mode & 0o777, 0o400)

    def test_real_cli_overlapping_known_children_exceed_application_cap(self):
        result, events, _, log = self.run_cpu("overlap")
        self.assert_stopped(result, "overlapping helpers|Application process cap|Worker died from a signal", log)
        births = [e for e in events if e["kind"] == "native" and e["evidence"]["kind"] == "birth"
            and not e["evidence"]["thread"]]
        self.assertEqual(len({e["evidence"]["child"] for e in births}), 2, log)

    def test_real_cli_stale_completed_lease_stops_even_with_living_guardian(self):
        result, _, _, log = self.run_cpu("stale")
        self.assert_stopped(result, "Stale.*completed monitor sample", log)
        proof = stage.read_json(Path(result["output"]) / "stalled-guardian.json")
        self.assertIs(proof["alive"], True)
        self.assertEqual(proof["pid"], result["watchdog_pid"])
        self.assertEqual(proof["process_start"], result["watchdog_start"])
        self.assertLessEqual(proof["clock"] - proof["lease"]["clock"], 3)

    def test_altered_source_rejected_before_Popen(self):
        job = self.reserve()
        self.source.write_bytes(b"# Changed after source-bound reservation.\n")
        with patch.object(subprocess, "Popen", side_effect=AssertionError("No changed-source launch")), \
                self.assertRaisesRegex(stage.HardViolation, "source inventory changed"):
            self.s.execute(job)
        self.assertIsNotNone(stage.stop_reason(self.directory))

    def test_malformed_request_rejected_before_Popen(self):
        job = self.reserve()
        request = Path(job["output"]) / "request.json"
        request.write_bytes(b"{not JSON\n")
        with patch.object(subprocess, "Popen", side_effect=AssertionError("No malformed launch")), \
                self.assertRaises(json.JSONDecodeError):
            self.s.execute(job)
        self.assertIsNotNone(stage.stop_reason(self.directory))

    def test_worker_facade_checks_new_authority_and_reservation_before_delegation(self):
        from scripts import stable_contact_task_worker as worker
        job = self.reserve()
        budget = SimpleNamespace(job=job, check=Mock())
        output, config = Path(job["output"]), job["config"]
        with patch.object(worker.shared, "run", return_value={"cpu_sentinel": True}) as run:
            self.assertEqual(worker.run(config, budget, output, self.s), {"cpu_sentinel": True})
            run.assert_called_once_with(config, budget, output, self.s)
            budget.check.assert_called_once()
        for key, value in (("authorization_id", campaign.contact.AUTH_ID),
                ("worker_module", "scripts.contact_task_worker"), ("process_policy", None)):
            with self.subTest(key=key), patch.object(self.s, key, value), \
                    patch.object(worker.shared, "run", side_effect=AssertionError("No bad facade delegation")), \
                    self.assertRaises(ValueError):
                worker.run(config, budget, output, self.s)
        for bad_config, bad_output in ((config | dict(updates=1), output), (config, self.root)):
            with patch.object(worker.shared, "run", side_effect=AssertionError("No bad request delegation")), \
                    self.assertRaises(ValueError):
                worker.run(bad_config, budget, bad_output, self.s)
        with patch.object(worker.shared, "run", side_effect=AssertionError("No perturbation dispatch")), \
                self.assertRaisesRegex(ValueError, "perturbation"):
            worker.run(config | dict(perturb=True), budget, output, self.s)
        self.s.cancel(job["id"])

    def test_fixed_stdin_runner_forwards_only_config_jobs_cap_and_new_supervisor(self):
        from scripts import run_stable_contact_task_campaign as runner
        from scripts import run_contact_task_campaign as shared
        request = dict(config=dict(operation="author", updates=0), jobs=1, runtime_cap_s=30)
        for state, exitcode in (("succeeded", 0), ("failed", 1)):
            with patch.object(sys, "argv", [str(ROOT / "scripts/run_stable_contact_task_campaign.py")]), \
                    patch.object(sys, "stdin", io.StringIO(json.dumps(request))), \
                    patch.object(campaign, "Supervisor", return_value=self.s) as constructor, \
                    patch.object(shared, "run", return_value=[dict(state=state)]) as run:
                self.assertEqual(runner.main(), exitcode)
                constructor.assert_called_once_with()
                run.assert_called_once_with(request["config"], jobs=1, runtime_cap_s=30, supervisor=self.s)
        self.assertFalse(self.directory.exists())

    def test_real_fixed_runner_cli_rejects_unbounded_and_alternate_account_input(self):
        for args, raw, reason in ((["--directory", str(self.directory)], "{}", "takes only bounded JSON stdin"),
                ([], "x" * (1024**2 + 1), "exceeds bound"),
                ([], json.dumps(dict(config={}, authorization=str(self.auth))), "Require config")):
            result = subprocess.run([PYTHON, "-B", str(ROOT / "scripts/run_stable_contact_task_campaign.py"), *args],
                input=raw, capture_output=True, text=True, timeout=5, cwd="/tmp/opencode",
                env=dict(os.environ) | process.ENVIRONMENT)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(reason, result.stderr)
        self.assertFalse(self.directory.exists())


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--cpu-worker":
        with patch.object(builtins, "__import__", side_effect=guarded_import):
            raise SystemExit(cpu_worker(sys.argv[1:]))
    unittest.main()
