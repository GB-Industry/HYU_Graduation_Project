"""Pure stdlib orchestration contracts. All workers/clocks/RSS are Python fakes.

No model compilation, native integration, actor imports, real workers or native
approval files are used. The sole real child is an explicitly fenced import probe.
"""
import importlib.abc
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import validate_functional_climbing as runner

XML = "<mujoco/>"
XML_SHA = hashlib.sha256(XML.encode()).hexdigest()
LEGACY_LIMITS = dict(max_attempts=12, max_wall_s=14400, workers=2,
    max_process_tree_rss_bytes=4294967296, episode_timeout_s=3000,
    publication_reserve_s=900, preflight_timeout_s=1800)


def fixture_inputs(declared):
    return dict(model_xml_sha256=XML_SHA, model_binary_sha256="b" * 64, mjcf_xml=XML,
        scene=dict(start_configuration=dict(LEFT_HAND="left_hand", RIGHT_HAND="right_hand",
            LEFT_FOOT="left_foot", RIGHT_FOOT="right_foot")), profile=declared["profile"], task=declared["task"],
        seed_qpos=[0., 0., 1., 1., 0., 0., 0.], dt_s=declared["timestep"])


class NoNativeImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in ("numpy", "mujoco", "gymnasium", "torch", "stable_baselines3", "sb3_contrib"):
            raise AssertionError("Pure orchestration attempted native/numerical/actor import: " + fullname)


def job(name="LF", *, deps=(), dt=.002, fixture="bench_lf"):
    return dict(id=name, fixture=fixture, timestep=dt,
        profile=dict(name="strong", grip_capacity=850., grip_fatigue_rate=.01, grip_recovery_rate=.05),
        task=dict(left_quality=1., right_quality=.3), foot_reference_mode="bounded", allocation_mode="constrained",
        preparation_mode="none" if fixture.startswith("bench_") else "bounded", preparation_s=4.,
        foot_path=dict(lift_s=8., reach_s=8., separation_s=2., bridge_s=2., separation_m=.01,
            clearance_m=.02, outward_m=.01, airborne_pitch_rad=0., clearance_margin_m=.001,
            tracking_mode="measured_root", support_coverage="all", root_translation_limit_m=.02, root_rotation_limit_rad=.05),
        moves=[["LEFT_FOOT", "foot_target"]], goal_contacts=dict(LEFT_HAND="left_hand", RIGHT_HAND="right_hand",
            LEFT_FOOT="foot_target", RIGHT_FOOT="right_foot"), min_pelvis_rise_m=None,
        requires_success=list(deps), record=True)


def config(jobs=None):
    return dict(format_version=runner.FORMAT, campaign_id="pure-qualification-test", native_authorized=False,
        # Existing fake clocks stay fixed; the new proposal ceiling is tested separately.
        training_authorized=False, limits={**LEGACY_LIMITS, "episode_timeout_s": 1500}, jobs=jobs or [job()],
        provisioned_refinement_slots=["R1-2ms", "R1-1ms", "R2-2ms", "R2-1ms"])


class FakeProcess:
    def __init__(self, finish, *, polls=0, code=0):
        self.finish, self.polls, self.code = finish, polls, code
        self.returncode, self.cleaned = None, False

    def poll(self):
        if self.polls:
            self.polls -= 1
            return None
        if self.returncode is None:
            self.finish()
            self.returncode = self.code
        return self.returncode

    def wait(self):
        return self.returncode


class Fakes:
    def __init__(self):
        self.now, self.rss = 100., 1024
        self.launches, self.processes = [], []
        self.blocked, self.negative = set(), set()
        self.records, self.delays, self.exitcodes = {}, {}, {}
        self.on_launch, self.on_finish = None, None
        self.tools = {}

    def clock(self):
        return self.now

    def sample(self):
        return self.rss

    def sleep(self, seconds):
        self.now += seconds

    def cleanup(self, process):
        process.cleaned = True

    def save_episode(self, folder, record):
        if not (folder / "attempt.json").exists():
            request = runner.read_receipt(folder / "worker-request.json")
            runner.write_json(folder / "attempt.json", dict(job_sha256=request["job_sha256"], manifest_sha256=request["manifest_sha256"]))
        for name, data in (("model.xml", XML.encode()), ("trajectory.npz", b"synthetic recorded stream")):
            (folder / name).write_bytes(data)
        runner.write_json(folder / "record.json", dict(synthetic=True))
        record = {**record, "artifacts_sha256": {name: runner.file_sha(folder / name)
            for name in ("model.xml", "trajectory.npz", "record.json")}}
        runner.write_json(folder / "functional-evidence.json", record)
        return runner.read_receipt(folder / "functional-evidence.json")

    def render(self, path, request):
        root = Path(request["campaign_root"])
        ledger = runner.read_receipt(root / "execution.json")
        output = path.parent / "artifacts"
        output.mkdir(exist_ok=True)
        artifacts, videos = {}, {}
        for key in request["render_selection"].values():
            if key is None:
                continue
            entry = ledger["attempts"][key]
            record = runner.load_worker_result(Path(entry["directory"]) / "worker-request.json")
            source = record["artifacts_sha256"]
            video = output / f"{key}.mp4"
            video.write_bytes(b"synthetic encoded video, not real native evidence")
            report = video.with_suffix(".json")
            runner.write_json(report, dict(physics_steps_executed=0, dynamics_replayed=False, forces_recomputed=False,
                video_alignment=dict(verified=True), input_identity=dict(record_sha256=source["record.json"],
                model_xml_sha256=source["model.xml"], trajectory_sha256=source["trajectory.npz"])))
            videos[key] = [str(video.relative_to(root))]
            artifacts.update({str(p.relative_to(root)): runner.file_sha(p) for p in (video, report)})
        return dict(complete=True, selection=request["render_selection"], videos=videos, artifacts_sha256=artifacts)

    def launch(self, kind, path):
        request = runner.read_receipt(path)
        name = request["job"]["id"] if request["job"] else None
        self.launches.append((kind, name))
        if self.on_launch:
            self.on_launch(kind, name, path)

        def finish():
            if kind in ("preflight", "baseline"):
                record = dict(complete=True, native_dispatch_ready=kind == "preflight" and name not in self.blocked,
                    baseline_only=kind == "baseline", native_steps=0, native_episodes=0, source_geometry=dict(feasible=True), classification=None,
                    controller_source_sha256=request["controller_source_sha256"],
                    request_sha256=runner.value_sha(request["job"]), model_xml_sha256=XML_SHA,
                    model_binary_sha256="b" * 64, fixture_inputs=fixture_inputs(request["job"]))
            elif kind == "episode":
                record = dict(complete=True, physical_success=name not in self.negative,
                    controller_source_sha256=request["controller_source_sha256"],
                    qualification_passed=name not in self.negative, native_steps=0 if name in self.negative else 1030,
                    job=request["job"], fixture_inputs=fixture_inputs(request["job"]),
                    raw_native_status="SOURCE_REJECTED" if name in self.negative else "SUCCESS")
            elif kind == "render":
                record = self.render(path, request)
            else:
                record = dict(complete=True, ok=True, qualification_passed=False)
            record.update(self.records.get((kind, name), {}))
            if self.on_finish:
                record = self.on_finish(kind, name, path, record)
            if record is not None:
                if kind == "episode" and "artifacts_sha256" not in record:
                    record = self.save_episode(path.parent, record)
                runner.worker_result(path, record)

        process = FakeProcess(finish, polls=self.delays.get((kind, name), 0), code=self.exitcodes.get((kind, name), 0))
        process.kind = kind
        self.processes.append(process)
        return process

    def arguments(self):
        return dict(clock=self.clock, rss_sampler=self.sample, launcher=self.launch,
                    cleanup=self.cleanup, sleep=self.sleep, boot=lambda: "boot-A")


class Workspace(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(dir="/tmp/opencode")))
        self.enterContext(patch.object(runner, "ROOT", self.root))
        self.enterContext(patch.object(runner, "runtime_identity", return_value={"python": "read-only-fake"}))
        self.enterContext(patch.object(runner, "git_commit", return_value="c" * 40))
        self.enterContext(patch.object(runner, "launch_worker", side_effect=AssertionError("Never launch a real worker")))
        fence = NoNativeImports()
        sys.meta_path.insert(0, fence)
        self.addCleanup(sys.meta_path.remove, fence)
        for folder in ("src/boulder_v1", "scripts", "tests", "configs", "outputs"):
            (self.root / folder).mkdir(parents=True, exist_ok=True)
        for path in ("src/boulder_v1/__init__.py", "scripts/validate_functional_climbing.py",
                     "scripts/functional_climbing_support.py", "tests/test_functional_climbing_runner.py", *runner.DEPS):
            (self.root / path).write_text("# frozen test input\n", encoding="ascii")
        self.output = self.root / "outputs/campaign"
        self.config_path = self.root / "configs/campaign.json"
        self.fake = Fakes()
        (self.root / "tools").mkdir()
        for name in ("ffmpeg", "ffprobe"):
            path = self.root / "tools" / name
            path.write_bytes(b"synthetic executable identity, never executed")
            self.fake.tools[name] = dict(path=str(path), sha256=runner.file_sha(path))

    def freeze(self, jobs=None, change=None):
        self.configuration = config(jobs)
        if change:
            change(self.configuration)
        self.config_path.write_text(json.dumps(self.configuration), encoding="ascii")
        self.manifest = runner.build_manifest(self.config_path, self.output)
        self.output.mkdir()
        runner.write_json(self.output / "manifest.json", self.manifest)
        self.manifest_sha = runner.file_sha(self.output / "manifest.json")

    def approve(self):
        self.approval = dict(format_version="functional_climbing_approval_v1", campaign_id=self.manifest["campaign_id"],
            manifest_sha256=self.manifest_sha, limits=self.configuration["limits"], native_authorized=True,
            training_authorized=False, user_authorization_text="Synthetic user approval in /tmp only; no real native work.")
        self.approval_path = self.root / "fake-approval.json"
        self.approval_path.write_text(json.dumps(self.approval), encoding="ascii")
        return self.approval_path

    def run_fake(self, selected=None, **kwargs):
        return runner.run_campaign(self.output, self.approval_path, authorize_native=True,
            selected=selected, render_tool_provider=lambda **kw: self.fake.tools, **{**self.fake.arguments(), **kwargs})

    def ledger(self):
        return runner.read_receipt(self.output / "execution.json")

    def report(self, invocation=1):
        return runner.read_receipt(self.output / "reports" / f"{invocation:04d}.json")


class ConfigTests(Workspace):
    def test_contact_proposal_is_three_bounded_unauthorized_prerequisites(self):
        project = Path(runner.__file__).resolve().parents[1]
        raw = runner.read_json(project / "configs/functional_climbing_contact_control_v1.json")
        self.assertIs(runner.validate_config(raw), raw)
        self.assertFalse(raw["native_authorized"] or raw["training_authorized"])
        self.assertEqual(raw["limits"], {**runner.LIMIT_CEILINGS, "max_attempts": 3})
        self.assertEqual(raw["provisioned_refinement_slots"], [])
        self.assertEqual([j["id"] for j in raw["jobs"]],
                         ["LF-contact-1ms", "RF-contact-1ms", "RH-LF-contact-chain-1ms"])
        self.assertTrue(all(j["qualification_scope"] == "prerequisite" and j["foot_path"]["tracking_mode"] == "contact"
                            and j["preparation_mode"] == "none" for j in raw["jobs"]))
        self.assertEqual(raw["jobs"][-1]["requires_success"], ["LF-contact-1ms", "RF-contact-1ms"])
        for field, value in (("landing_position_limit_m", .000251), ("tracking_position_limit_m", .0021),
                             ("clearance_margin_m", .0009)):
            edited = copy.deepcopy(raw)
            edited["jobs"][0]["foot_path"][field] = value
            with self.assertRaises(ValueError):
                runner.validate_config(edited)

    def test_legacy_configs_and_persisted_request_shapes_are_unchanged(self):
        project = Path(runner.__file__).resolve().parents[1]
        for name in ("functional_climbing_qualification.json", "functional_climbing_refinement1.json"):
            raw = runner.read_json(project / "configs" / name)
            original = copy.deepcopy(raw)
            self.assertIs(runner.validate_config(raw, generation="refinement" in name), raw)
            self.assertEqual(raw, original)
            self.assertTrue(all(set(j["foot_path"]) == runner.PATH_FIELDS and "source_startup" not in j
                                for j in raw["jobs"]))
        self.freeze()
        request = runner.worker_request(self.output / "preflight/legacy", "preflight", self.manifest_sha,
                                        job=self.configuration["jobs"][0])
        persisted = runner.read_receipt(request)
        self.assertEqual(persisted["job"], job())
        self.assertEqual(persisted["job_sha256"], runner.value_sha(job()))
        self.assertNotIn("source_startup", persisted["job"])
        self.assertNotIn("source_startup", runner.physical_binding(job(), dict(fixture_inputs=fixture_inputs(job()),
            model_xml_sha256=XML_SHA, model_binary_sha256="b" * 64)))

    def test_engineering_v2_is_a_fresh_unauthorized_macro1_clone_with_explicit_defaults(self):
        project = Path(runner.__file__).resolve().parents[1]
        base = runner.read_json(project / "configs/functional_climbing_qualification.json")
        proposed = runner.read_json(project / "configs/functional_climbing_engineering_v2.json")
        original = copy.deepcopy(proposed)
        self.assertIs(runner.validate_config(proposed), proposed)
        self.assertEqual(proposed, original)
        self.assertEqual(proposed["campaign_id"], "functional-climbing-macro1-engineering-v2")
        self.assertNotEqual(proposed["campaign_id"], base["campaign_id"])
        self.assertFalse(proposed["native_authorized"] or proposed["training_authorized"])
        self.assertEqual(proposed["limits"], base["limits"])
        self.assertEqual(proposed["provisioned_refinement_slots"], base["provisioned_refinement_slots"])
        self.assertEqual(len(proposed["jobs"]), 8)
        for old, new in zip(base["jobs"], proposed["jobs"], strict=True):
            self.assertEqual({k: v for k, v in new.items() if k not in ("foot_path", "source_startup")},
                             {k: v for k, v in old.items() if k != "foot_path"})
            self.assertEqual(new["source_startup"], runner.SOURCE_STARTUP_FIELDS)
            self.assertEqual({k: new["foot_path"][k] for k in runner.PATH_FIELDS},
                             {**old["foot_path"], "tracking_mode": "coordinated"})
            self.assertEqual({k: new["foot_path"][k] for k in runner.COORDINATED_PATH_FIELDS},
                             runner.COORDINATED_PATH_FIELDS)

    def test_coordinated_fields_are_optional_only_in_coordinated_mode_and_never_ignored(self):
        raw = config()
        path = raw["jobs"][0]["foot_path"]
        path["tracking_mode"] = "coordinated"
        self.assertIs(runner.validate_config(raw), raw)
        for key, default in runner.COORDINATED_PATH_FIELDS.items():
            path[key] = default
            self.assertIs(runner.validate_config(raw), raw)
        for mode in ("measured_root", "nominal"):
            path["tracking_mode"] = mode
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                runner.validate_config(raw)
        path["tracking_mode"] = "coordinated"
        path["unknown_governor_kwarg"] = .1
        with self.assertRaises(ValueError):
            runner.validate_config(raw)

    def test_coordinated_values_and_landing_tracking_bounds_fail_closed(self):
        for key in runner.COORDINATED_PATH_FIELDS:
            for value in (True, False, None, "0.1", -.1, float("nan"), float("inf")):
                raw = config()
                raw["jobs"][0]["foot_path"].update(tracking_mode="coordinated", **{key: value})
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    runner.validate_config(raw)
        for changes in (dict(governor_response_s=0.), dict(landing_position_limit_m=.000501),
                        dict(landing_rotation_limit_rad=.001001), dict(tracking_position_limit_m=.0001),
                        dict(tracking_rotation_limit_rad=.0001)):
            raw = config()
            raw["jobs"][0]["foot_path"].update(tracking_mode="coordinated", **changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                runner.validate_config(raw)
        raw = config()
        raw["jobs"][0]["foot_path"].update(tracking_mode="coordinated", landing_position_limit_m=.0005,
                                            landing_rotation_limit_rad=.001)
        self.assertIs(runner.validate_config(raw), raw)

    def test_source_startup_requires_exact_declared_spec_and_binds_physical_family(self):
        raw = config()
        declared = raw["jobs"][0]
        declared["source_startup"] = dict(runner.SOURCE_STARTUP_FIELDS)
        self.assertIs(runner.validate_config(raw), raw)
        receipt = dict(fixture_inputs=fixture_inputs(declared), model_xml_sha256=XML_SHA, model_binary_sha256="b" * 64)
        legacy = {k: v for k, v in declared.items() if k != "source_startup"}
        bound = runner.physical_binding(declared, receipt)
        self.assertEqual(bound, {**runner.physical_binding(legacy, receipt), "source_startup": declared["source_startup"]})
        self.assertNotEqual(runner.value_sha(legacy), runner.value_sha(declared))
        for key in runner.SOURCE_STARTUP_FIELDS:
            invalid = [True, False, None, float("nan"), float("inf"), "unknown"]
            invalid += [4.] if key == "max_iterations" else []
            invalid += [0, 3, 5] if key == "max_iterations" else [0., .3]
            for value in invalid:
                candidate = copy.deepcopy(raw)
                candidate["jobs"][0]["source_startup"][key] = value
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    runner.validate_config(candidate)
            candidate = copy.deepcopy(raw)
            del candidate["jobs"][0]["source_startup"][key]
            with self.assertRaises(ValueError):
                runner.validate_config(candidate)
        for value in (None, False, [], {**runner.SOURCE_STARTUP_FIELDS, "unknown": .1}):
            candidate = copy.deepcopy(raw)
            candidate["jobs"][0]["source_startup"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                runner.validate_config(candidate)

    def test_new_request_and_static_binding_retain_all_declared_parameters(self):
        declared = job()
        declared["foot_path"].update(tracking_mode="coordinated", **runner.COORDINATED_PATH_FIELDS)
        declared["source_startup"] = dict(runner.SOURCE_STARTUP_FIELDS)
        self.freeze([declared])
        arguments = self.fake.arguments(); arguments.pop("boot")
        result = runner.static_campaign(self.output, **arguments)[0]["result"]
        request = next(self.output.glob("preflight-*/*/worker-request.json"))
        persisted = runner.read_receipt(request)
        self.assertEqual(persisted["job"], declared)
        self.assertEqual(persisted["job_sha256"], runner.value_sha(declared))
        self.assertEqual(result["request_sha256"], runner.value_sha(declared))
        self.assertEqual(runner.root_binding(self.output, self.manifest, declared["id"])["source_startup"],
                         declared["source_startup"])
        self.assertEqual(self.fake.launches, [("preflight", declared["id"])])
        self.assertFalse((self.output / "execution.json").exists())

    def test_realistic_bench_short_outboard_and_one_ms_configs(self):
        jobs = [job(), job("RF", fixture="bench_rf"), job("one-ms", deps=["LF"], dt=.001),
                job("connected", fixture="short"), job("long", fixture="outboard_two_level")]
        self.assertIs(runner.validate_config(config(jobs))["jobs"], jobs)

    def test_config_authority_and_unknown_fields_fail_closed(self):
        for change in ({"native_authorized": True}, {"training_authorized": True}, {"authorize_native": True}, {"format_version": "old"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                runner.validate_config({**config(), **change})

    def test_preparation_duration_is_required_finite_positive_and_native_integral(self):
        for fixture in ("bench_lf", "short"):
            for dt in (.001, .002):
                for value in (None, True, False, 0., -1., "4", float("nan"), float("inf"), 1e308, dt / 2, 4. + dt / 2):
                    raw = config([job(dt=dt, fixture=fixture)])
                    raw["jobs"][0]["preparation_s"] = value
                    with self.subTest(fixture=fixture, dt=dt, value=value), self.assertRaises(ValueError):
                        runner.validate_config(raw)
                for value in (4, 4., 4. + dt):
                    raw = config([job(dt=dt, fixture=fixture)])
                    raw["jobs"][0]["preparation_s"] = value
                    self.assertIs(runner.validate_config(raw), raw)
        raw = config(); del raw["jobs"][0]["preparation_s"]
        with self.assertRaisesRegex(ValueError, "Malformed concrete job"):
            runner.validate_config(raw)

    def test_preparation_duration_is_bound_by_request_and_physical_family(self):
        declared = job()
        inputs = fixture_inputs(declared)
        receipt = dict(fixture_inputs=inputs, model_xml_sha256=inputs["model_xml_sha256"],
                       model_binary_sha256=inputs["model_binary_sha256"])
        bound = runner.physical_binding(declared, receipt)
        changed = {**declared, "preparation_s": 5.}
        self.assertEqual(bound["preparation_s"], 4.)
        self.assertNotEqual(runner.value_sha(declared), runner.value_sha(changed))
        self.assertNotEqual(bound, runner.physical_binding(changed, receipt))

    def test_actual_config_declares_eight_primary_four_slots_and_mirrored_connected_roles(self):
        path = Path(runner.__file__).resolve().parents[1] / "configs/functional_climbing_qualification.json"
        actual = runner.validate_config(runner.read_json(path))
        jobs = {j["id"]: j for j in actual["jobs"]}
        benches = ["LF-bench-2ms", "RF-bench-2ms", "LF-bench-1ms", "RF-bench-1ms"]
        self.assertEqual(set(jobs), {*benches, "D-connected-2ms", "C-connected-2ms", "six-outboard-2ms", "eight-outboard-2ms"})
        self.assertEqual(len(actual["provisioned_refinement_slots"]), 4)
        self.assertEqual(actual["limits"], LEGACY_LIMITS)
        self.assertIs(actual["native_authorized"], False)
        self.assertIs(actual["training_authorized"], False)
        self.assertEqual({j["preparation_s"] for j in jobs.values()}, {4.})
        self.assertEqual({j["profile"]["grip_capacity"] for j in jobs.values()}, {850.})
        self.assertEqual({j["profile"]["grip_fatigue_rate"] for j in jobs.values()}, {.01})
        self.assertEqual({j["profile"]["grip_recovery_rate"] for j in jobs.values()}, {.05})
        self.assertTrue(all(j["record"] is True for j in jobs.values()))
        for side in ("LF", "RF"):
            two, one = jobs[f"{side}-bench-2ms"], jobs[f"{side}-bench-1ms"]
            self.assertEqual((two["timestep"], one["timestep"]), (.002, .001))
            self.assertEqual(two["requires_success"], [])
            self.assertEqual(one["requires_success"], [two["id"]])
            self.assertEqual(two["preparation_mode"], "none")
            self.assertEqual(one["preparation_mode"], "none")
        self.assertEqual(jobs["D-connected-2ms"]["task"], dict(left_quality=1., right_quality=.3))
        self.assertEqual(jobs["C-connected-2ms"]["task"], dict(left_quality=.3, right_quality=1.))
        self.assertEqual(jobs["D-connected-2ms"]["moves"], [["LEFT_HAND", "left_reach_target"],
            ["RIGHT_HAND", "reach_target"], ["RIGHT_FOOT", "right_foot_target"]])
        self.assertEqual(jobs["C-connected-2ms"]["moves"], [["RIGHT_HAND", "reach_target"],
            ["LEFT_HAND", "left_reach_target"], ["LEFT_FOOT", "foot_target"]])
        for key in ("D-connected-2ms", "C-connected-2ms"):
            self.assertEqual(jobs[key]["requires_success"], benches)
            self.assertEqual(jobs[key]["preparation_mode"], "bounded")
        self.assertEqual(jobs["six-outboard-2ms"]["requires_success"], ["D-connected-2ms", "C-connected-2ms"])
        self.assertEqual(jobs["eight-outboard-2ms"]["requires_success"], ["six-outboard-2ms"])
        for key, count in (("six-outboard-2ms", 6), ("eight-outboard-2ms", 8)):
            self.assertEqual(len(jobs[key]["moves"]), count)
            self.assertEqual(jobs[key]["fixture"], "outboard_two_level")
            self.assertEqual(jobs[key]["task"], dict(left_quality=1., right_quality=1.))
        current = dict(controller_source_sha256="d" * 64)
        records = {key: dict(complete=True, physical_success=True, qualification_passed=True) for key in jobs}
        ledger = dict(attempts={key: dict(job=j, controller_source_sha256="c" * 64) for key, j in jobs.items()})
        self.assertEqual(runner.role_witnesses(records, ledger, current["controller_source_sha256"]), {})
        for declared in jobs.values():
            if declared["requires_success"]:
                self.assertFalse(runner.role_ready(declared, {}, dict(attempts={}), current))
                self.assertFalse(runner.role_ready(declared, records, ledger, current))

    def test_deferred_conditional_preflight_binds_model_without_releasing_native_work(self):
        path = Path(runner.__file__).resolve().parents[1] / "configs/functional_climbing_qualification.json"
        self.freeze(runner.read_json(path)["jobs"])
        conditionals = {"six-outboard-2ms", "eight-outboard-2ms"}
        self.fake.blocked.update(conditionals)
        for key in conditionals:
            self.fake.records[("preflight", key)] = dict(backend="fake_guarded_source_only", nominal_chain_deferred=True)
        arguments = self.fake.arguments(); arguments.pop("boot")
        results = runner.static_campaign(self.output, **arguments)
        frozen = runner.read_receipt(self.output / "manifest.json")
        for row in results:
            if row["job_id"] in conditionals:
                self.assertFalse(row["result"]["native_dispatch_ready"])
                self.assertTrue(row["result"]["nominal_chain_deferred"])
                binding = runner.root_binding(self.output, frozen, row["job_id"])
                self.assertEqual(binding["preparation_s"], 4.)
                self.assertEqual(binding["model_xml_sha256"], XML_SHA)
        self.assertTrue(all(kind == "preflight" for kind, _ in self.fake.launches))
        self.assertFalse((self.output / "execution.json").exists())

    def test_limits_reject_booleans_nonfinite_missing_and_excessive(self):
        for key in runner.LIMIT_CEILINGS:
            for value in (True, 0, -1, float("inf"), float("nan"), runner.LIMIT_CEILINGS[key] + 1):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    raw = config(); raw["limits"][key] = value
                    runner.validate_config(raw)
        raw = config(); del raw["limits"]["workers"]
        with self.assertRaises(ValueError):
            runner.validate_config(raw)

    def test_path_native_clock_root_bounds_and_complete_support_are_fixed(self):
        for key, value in (("tracking_mode", "frozen_root"), ("support_coverage", "sampled"),
                ("root_translation_limit_m", .03), ("root_rotation_limit_rad", .06),
                ("bridge_s", .003), ("reach_s", .006), ("separation_m", 0), ("lift_s", 50),
                ("airborne_pitch_rad", True), ("airborne_pitch_rad", "pitch"), ("clearance_m", -1)):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                raw = config(); raw["jobs"][0]["foot_path"][key] = value
                runner.validate_config(raw)

    def test_profile_task_record_preparation_and_goal_contracts(self):
        changes = [("profile", {"name": "missing"}), ("task", {"left_quality": True, "right_quality": .3}),
            ("record", False), ("preparation_mode", "bounded"), ("allocation_mode", "legacy"),
            ("min_pelvis_rise_m", True), ("timestep", True), ("moves", [[["LEFT_FOOT"], "target"]]),
            ("goal_contacts", {"LEFT_FOOT": "foot_target"})]
        for key, value in changes:
            with self.subTest(key=key), self.assertRaises(ValueError):
                raw = config(); raw["jobs"][0][key] = value
                runner.validate_config(raw)

    def test_dependencies_disallow_truthy_ids_slots_duplicates_and_cycles(self):
        for deps in ([True], ["R1-2ms"], ["missing"], ["LF"], "LF"):
            with self.subTest(deps=deps), self.assertRaises(ValueError):
                runner.validate_config(config([job(deps=deps)]))
        for jobs in ([job(), job()], [job("A", deps=["B"]), job("B", deps=["A"])],
                     [job("A"), job("B", deps=["A", "A"])]):
            with self.assertRaises(ValueError):
                runner.validate_config(config(jobs))

    def test_provisioned_slots_are_names_not_dispatchable_requests(self):
        raw = config(); raw["provisioned_refinement_slots"] = [{"id": "R1", "fixture": "short"}]
        with self.assertRaises(ValueError):
            runner.validate_config(raw)
        raw = config(); raw["provisioned_refinement_slots"] = ["LF"]
        with self.assertRaises(ValueError):
            runner.validate_config(raw)


class PlanTests(Workspace):
    def test_engineering_draft_plan_binds_complete_current_inventory_without_freezing_or_authority(self):
        project = Path(runner.__file__).resolve().parents[1]
        with patch.object(runner, "ROOT", project), \
                patch.object(runner.importlib, "import_module", side_effect=AssertionError("No application/helper import")):
            manifest = runner.build_manifest(project / "configs/functional_climbing_engineering_v2.json")
            inventory = runner.source_hashes()
        self.assertEqual(manifest["files_sha256"], inventory)
        self.assertEqual(manifest["src_inventory"], sorted(p for p in inventory if p.startswith("src/")))
        for name in ("static_control", "geometry_preflight", "foot_planning", "foot_transfer", "climbing_skills"):
            self.assertIn(f"src/boulder_v1/{name}.py", manifest["src_inventory"])
        for name in ("static_control", "geometry_preflight"):
            self.assertNotIn(f"src/boulder_v1/{name}.py", runner.CONTROLLER_FILES)
        self.assertEqual(manifest["generation_index"], 0)
        self.assertFalse(manifest["native_authorized"] or manifest["training_authorized"])
        self.assertIsNone(manifest["output_root"])
        self.assertFalse(self.output.exists())

    def test_actual_config_plan_stays_unauthorized_under_native_import_traps(self):
        project = Path(runner.__file__).resolve().parents[1]
        path = project / "configs/functional_climbing_qualification.json"
        code = ("import importlib.abc,sys\n"
            "class Fence(importlib.abc.MetaPathFinder):\n"
            " def find_spec(self,n,path=None,target=None):\n"
            "  if n.split('.')[0] in ('numpy','mujoco','gymnasium','torch','boulder_v1','psutil'): raise AssertionError(n)\n"
            "sys.meta_path.insert(0,Fence())\nfrom scripts import validate_functional_climbing as r\n"
            "# TEST_ONLY: this import/config probe must not spawn nested Git.\n"
            "r.git_commit=lambda: '0'*40\n"
            f"raise SystemExit(r.main(['--plan','--config',{str(path)!r}]))\n")
        process = subprocess.run([sys.executable, "-B", "-c", code], cwd=project, check=False,
            env={**os.environ, "PYTHONPATH": f"{project / 'src'}:{project}", "PYTHONDONTWRITEBYTECODE": "1"},
            capture_output=True, text=True)
        self.assertEqual(process.returncode, 0, f"Plan import probe failed:\n{process.stderr}\nstdout:\n{process.stdout}")
        manifest = json.loads(process.stdout)
        self.assertEqual(manifest["git_commit"], "0" * 40)
        self.assertEqual(len(manifest["config"]["jobs"]), 8)
        self.assertEqual(len(manifest["config"]["provisioned_refinement_slots"]), 4)
        self.assertFalse(manifest["native_authorized"])
        self.assertFalse(manifest["training_authorized"])
        self.assertIsNone(manifest["output_root"])
        self.assertEqual({j["preparation_s"] for j in manifest["config"]["jobs"]}, {4.})

    def test_plan_stdout_has_complete_inventory_without_output_or_helpers(self):
        self.config_path.write_text(json.dumps(config()), encoding="ascii")
        with patch.object(runner.importlib, "import_module", side_effect=AssertionError("No helper import")), \
                patch.object(runner, "static_campaign", side_effect=AssertionError("No static work")), \
                patch.object(sys, "stdout", new=io.StringIO()) as stream:
            self.assertEqual(runner.main(["--plan", "--config", str(self.config_path)]), 0)
        manifest = json.loads(stream.getvalue())
        self.assertEqual(manifest["src_inventory"], ["src/boulder_v1/__init__.py"])
        self.assertEqual(manifest["src_count"], 1)  # No hard-coded core-37/core-40 shortcut.
        self.assertIsNone(manifest["output_root"])
        self.assertFalse(manifest["native_authorized"])
        self.assertFalse(self.output.exists())

    def test_plan_optional_output_exclusive_and_verify_freeze(self):
        self.config_path.write_text(json.dumps(config()), encoding="ascii")
        args = ["--plan", "--config", str(self.config_path), "--output", str(self.output)]
        self.assertEqual(runner.main(args), 0)
        original = (self.output / "manifest.json").read_bytes()
        runner.verify_manifest(self.output)
        with patch.object(sys, "stderr", io.StringIO()), self.assertRaises(SystemExit):
            runner.main(args)
        self.assertEqual(original, (self.output / "manifest.json").read_bytes())

    def test_freeze_rejects_add_delete_edit_config_runtime_and_git(self):
        self.freeze()
        for path in ("src/boulder_v1/extra.py", "scripts/extra.py", "tests/extra.py", "configs/extra.json"):
            file = self.root / path; file.write_text("changed", encoding="ascii")
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "inventory changed"):
                runner.verify_manifest(self.output)
            file.unlink()
        source = self.root / "src/boulder_v1/__init__.py"
        original = source.read_bytes(); source.unlink()
        with self.assertRaises(ValueError):
            runner.verify_manifest(self.output)
        source.write_bytes(original + b"# changed\n")
        with self.assertRaises(ValueError):
            runner.verify_manifest(self.output)
        source.write_bytes(original)
        with patch.object(runner, "runtime_identity", return_value={"foreign": True}), self.assertRaises(ValueError):
            runner.verify_manifest(self.output)
        with patch.object(runner, "git_commit", return_value="d" * 40), self.assertRaises(ValueError):
            runner.verify_manifest(self.output)
        self.config_path.write_text(json.dumps(config([job("other")])) )
        with self.assertRaisesRegex(ValueError, "config changed"):
            runner.verify_manifest(self.output)

    def test_canonical_paths_and_duplicate_nonfinite_json_rejected(self):
        (self.root / "outputs/link").symlink_to(self.root, target_is_directory=True)
        for path in (self.root / "outside", self.root / "outputs/link/escape", self.root / "outputs"):
            with self.assertRaises(ValueError):
                runner.checked_output(path)
        for text in ('{"a":1,"a":2}', '{"a":NaN}', '{"a":1e999}'):
            self.config_path.write_text(text)
            with self.assertRaises(ValueError):
                runner.read_json(self.config_path)

    def test_receipt_checksum_is_verified(self):
        self.output.mkdir()
        path = self.output / "receipt.json"
        runner.write_json(path, {"a": 1})
        value = json.loads(path.read_text()); value["a"] = 2
        path.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, "checksum"):
            runner.read_receipt(path)

    def test_fresh_process_import_and_plan_trap_has_no_native_modules(self):
        project = Path(runner.__file__).resolve().parents[1]
        self.config_path.write_text(json.dumps(config()), encoding="ascii")
        code = ("import importlib.abc,sys\n"
            "class Fence(importlib.abc.MetaPathFinder):\n"
            " def find_spec(self,n,path=None,target=None):\n"
            "  if n.split('.')[0] in ('numpy','mujoco','gymnasium','torch','boulder_v1','psutil'): raise AssertionError(n)\n"
            "sys.meta_path.insert(0,Fence())\nfrom scripts import validate_functional_climbing as r\n"
            f"r.ROOT=r.Path({str(self.root)!r})\nr.runtime_identity=lambda: {{'synthetic':True}}\n"
            "r.git_commit=lambda: 'c'*40\n"
            f"assert r.main(['--plan','--config',{str(self.config_path)!r}]) == 0\n"
            "assert not any(n in sys.modules for n in ('numpy','mujoco','gymnasium','torch','boulder_v1'))")
        # Only a plan/import probe, never launch_worker or native CLI modes.
        process = subprocess.run([sys.executable, "-B", "-c", code], cwd=project, check=True,
                                 env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}, capture_output=True, text=True)
        self.assertFalse(json.loads(process.stdout)["native_authorized"])


class AuthorizationTests(Workspace):
    def test_closed_campaign_run_and_refreeze_stop_before_verification_clocks_locks_or_workers(self):
        self.freeze(); self.approve()
        before = {str(p.relative_to(self.root)): p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        with patch.object(runner, "CLOSED_CAMPAIGN_MANIFESTS", {self.manifest_sha}), \
                patch.object(runner, "verify_manifest", side_effect=AssertionError("Closure precedes current-source checks")), \
                patch.object(runner, "generation_chain", side_effect=AssertionError("Closure precedes history checks")), \
                patch.object(runner, "require_campaign_inactive", side_effect=AssertionError("No process scan")), \
                patch.object(runner, "write_json", side_effect=AssertionError("No closed-root writes")):
            for operation in (lambda: self.run_fake(clock=lambda: self.fail("No clock")),
                              lambda: runner.refreeze_campaign(self.output, self.config_path,
                                  clock=lambda: self.fail("No clock")),
                              lambda: runner.refreeze_campaign(self.output, self.config_path, repair_bootstrap=True,
                                  clock=lambda: self.fail("No repair clock"))):
                with self.assertRaisesRegex(ValueError, "campaign closed by user"):
                    operation()
        self.assertEqual(self.fake.launches, [])
        self.assertEqual(before, {str(p.relative_to(self.root)): p.read_bytes() for p in self.root.rglob("*") if p.is_file()})
        self.assertFalse((self.output / "execution.lock").exists())
        self.assertFalse((self.output / "campaign-start.json").exists())

    def test_closed_root_and_descendants_cannot_gain_authority_from_any_approval(self):
        self.freeze(); self.approve()
        self.assertIn(runner.BOOTSTRAP_FAILURE["manifest_sha256"], runner.CLOSED_CAMPAIGN_MANIFESTS)
        with patch.object(runner, "CLOSED_CAMPAIGN_MANIFESTS", {self.manifest_sha}):
            for manifest, sha in ((self.manifest, self.manifest_sha),
                                  ({**self.manifest, "generation_index": 1, "root_manifest_sha256": self.manifest_sha}, "d" * 64)):
                with self.assertRaisesRegex(ValueError, "campaign closed by user"):
                    runner.validate_authorization(self.approval, manifest, sha)

    def test_run_requires_both_flag_and_explicit_approval_before_clock_or_launch(self):
        self.freeze(); self.approve()
        with patch.object(runner, "run_campaign", side_effect=AssertionError("No unauthorized run")), \
                patch.object(sys, "stderr", io.StringIO()):
            for extra in ([], ["--authorize-native"], ["--approval", str(self.approval_path)]):
                with self.subTest(extra=extra), self.assertRaises(SystemExit):
                    runner.main(["--run", "--output", str(self.output), *extra])
        with self.assertRaises(ValueError):
            runner.run_campaign(self.output, self.approval_path, clock=lambda: self.fail("No clock before approval"))
        self.assertFalse((self.output / "execution.json").exists())

    def test_approval_is_exact_manifest_campaign_limits_and_user_text(self):
        self.freeze(); self.approve()
        for key, value in (("campaign_id", "historical-18-of-19"), ("manifest_sha256", "f" * 64),
                ("native_authorized", 1), ("training_authorized", True), ("user_authorization_text", "  "),
                ("limits", {**self.approval["limits"], "max_attempts": 19})):
            with self.subTest(key=key), self.assertRaises(ValueError):
                runner.validate_authorization({**self.approval, key: value}, self.manifest, self.manifest_sha)
        self.approval["limits"] = {**self.approval["limits"], "workers": True}
        with self.assertRaises(ValueError):
            runner.validate_authorization(self.approval, self.manifest, self.manifest_sha)

    def test_invalid_approval_does_not_start_native_campaign_or_import_helper(self):
        self.freeze(); self.approve()
        self.approval["manifest_sha256"] = "0" * 64
        self.approval_path.write_text(json.dumps(self.approval))
        with self.assertRaises(ValueError):
            self.run_fake()
        self.assertEqual(self.fake.launches, [])
        self.assertFalse((self.output / "campaign-start.json").exists())

    def test_no_physics_resume_cli_and_no_flags_on_plan(self):
        with patch.object(sys, "stderr", io.StringIO()):
            for args in (["--resume"], ["--plan", "--authorize-native"], ["--preflight", "--approval", "anything"]):
                with self.subTest(args=args), self.assertRaises(SystemExit):
                    runner.main(args)


class CampaignTests(Workspace):
    def test_report_embeds_the_exact_checksummed_ledger_on_first_and_later_publications(self):
        self.freeze([job("A"), job("B")]); self.approve()
        for invocation, name in enumerate(("A", "B"), 1):
            self.assertTrue(self.run_fake([name]))
            embedded = self.report(invocation)["ledger"]
            self.assertEqual(embedded, self.ledger())
            self.assertEqual(embedded["payload_sha256"], runner.value_sha(
                {k: v for k, v in embedded.items() if k != "payload_sha256"}))

    def test_fresh_jobs_prerequisites_and_full_report_keep_refinement_slots_unspent(self):
        self.freeze([job("B", deps=["A"]), job("A"), job("independent")]); self.approve()
        self.assertTrue(self.run_fake())
        self.assertEqual([k for kind, k in self.fake.launches if kind == "episode"], ["A", "B", "independent"])
        ledger = self.ledger()
        self.assertEqual(set(ledger["attempts"]), {"A", "B", "independent"})
        self.assertTrue(all(e["state"] == "complete" and e["wall_reserved_s"] == 0 for e in ledger["attempts"].values()))
        self.assertEqual(ledger["state"], "sealed")
        self.assertTrue(self.report()["all_jobs_collected"])
        self.assertEqual(self.report()["provisioned_refinement_slots"], config()["provisioned_refinement_slots"])
        self.assertTrue(all(p.cleaned for p in self.fake.processes))

    def test_zero_interval_source_negative_keeps_independent_work_and_blocks_dependency(self):
        self.freeze([job("source-rejected"), job("child", deps=["source-rejected"]), job("independent")]); self.approve()
        self.fake.negative.add("source-rejected")
        self.assertTrue(self.run_fake())
        report = self.report()
        self.assertEqual(report["records"][1]["state"], "BLOCKED_DEPENDENCY")
        self.assertEqual(report["records"][0]["result"]["native_steps"], 0)
        self.assertFalse(report["records"][0]["result"]["physical_success"])
        self.assertEqual(set(self.ledger()["attempts"]), {"source-rejected", "independent"})
        self.assertTrue(report["evidence_complete"])
        self.assertFalse(report["all_jobs_collected"])

    def test_preflight_blocked_is_not_a_spent_attempt_or_physical_failure(self):
        self.freeze([job("blocked"), job("child", deps=["blocked"]), job("independent")]); self.approve()
        self.fake.blocked.add("blocked")
        self.assertTrue(self.run_fake())
        self.assertEqual(set(self.ledger()["attempts"]), {"independent"})
        self.assertEqual([r["state"] for r in self.report()["records"]], ["BLOCKED_PREFLIGHT", "BLOCKED_DEPENDENCY", "complete"])
        self.assertFalse((self.output / "jobs/blocked").exists())

    def test_truthy_qualification_or_physical_flags_cannot_release_dependencies(self):
        for field, value in (("physical_success", 1), ("qualification_passed", "true"), ("complete", 1)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                runner.episode_complete({"complete": True, "physical_success": True, "qualification_passed": True, field: value})
        self.assertFalse(runner.qualified({"complete": True, "physical_success": 1, "qualification_passed": True}))
        with self.assertRaises(ValueError):
            runner.episode_complete(dict(complete=True, physical_success=False, qualification_passed=True))

    def test_write_ahead_dispatch_and_exclusive_attempt_exist_before_fake_episode(self):
        self.freeze(); self.approve()
        def before(kind, name, path):
            if kind == "episode":
                entry = self.ledger()["attempts"][name]
                self.assertEqual(entry["state"], "dispatched")
                self.assertEqual(entry["wall_reserved_s"], 1500)
                dispatch = runner.read_receipt(path.parent / "dispatch.json")
                self.assertEqual(dispatch["worker_request_sha256"], runner.file_sha(path))
                # Fake the child exclusive attempt marker, not real helper execution.
                runner.write_json(path.parent / "attempt.json", {"synthetic": True})
                with self.assertRaises(FileExistsError):
                    runner.write_json(path.parent / "attempt.json", {"synthetic": True})
        self.fake.on_launch = before
        self.assertTrue(self.run_fake())

    def test_worker_failure_marks_spent_unconfirmed_and_never_retries(self):
        self.freeze([job("A"), job("later")]); self.approve()
        self.fake.exitcodes[("episode", "A")] = 1
        self.assertFalse(self.run_fake())
        ledger = self.ledger()
        self.assertEqual(ledger["attempts"]["A"]["state"], "unconfirmed")
        self.assertEqual(ledger["attempts"]["A"]["wall_charged_s"], 1500)
        before = list(self.fake.launches)
        self.assertFalse(self.run_fake())
        self.assertEqual(self.fake.launches, before)
        self.assertEqual(self.ledger()["state"], "failed_closed")

    def test_missing_result_stops_all_further_dispatches(self):
        self.freeze([job("A"), job("later")]); self.approve()
        self.fake.on_finish = lambda kind, name, path, record: None if kind == "episode" else record
        self.assertFalse(self.run_fake())
        self.assertEqual([k for kind, k in self.fake.launches if kind == "episode"], ["A"])
        self.assertEqual(self.ledger()["attempts"]["A"]["state"], "unconfirmed")

    def test_incomplete_evidence_and_corrupt_worker_binding_fail_closed(self):
        self.freeze([job("A"), job("later")]); self.approve()
        self.fake.records[("episode", "A")] = {"complete": False}
        self.assertFalse(self.run_fake())
        self.assertIn("Incomplete native evidence", self.report()["errors"][0])
        self.assertEqual(set(self.ledger()["attempts"]), {"A"})

    def test_same_manifest_continuation_only_fresh_jobs_same_original_deadline(self):
        self.freeze([job("A"), job("B", deps=["A"])]); self.approve()
        self.assertTrue(self.run_fake(["A"]))
        before = self.ledger()
        first_hash = runner.file_sha(self.output / "jobs/A/worker-result.json")
        self.fake.now += 100
        self.assertTrue(self.run_fake(["B"]))
        after = self.ledger()
        self.assertEqual(after["started_monotonic_s"], before["started_monotonic_s"])
        self.assertEqual(after["deadline_monotonic_s"], before["deadline_monotonic_s"])
        self.assertEqual(after["start_receipt_sha256"], before["start_receipt_sha256"])
        self.assertEqual(first_hash, runner.file_sha(self.output / "jobs/A/worker-result.json"))
        self.assertEqual([k for kind, k in self.fake.launches if kind == "episode"], ["A", "B"])
        self.assertTrue(self.report(2)["all_jobs_collected"])

    def test_changed_boot_or_regressed_clock_cannot_continue(self):
        self.freeze([job("A"), job("B")]); self.approve()
        self.assertTrue(self.run_fake(["A"]))
        before = list(self.fake.launches)
        self.assertFalse(self.run_fake(["B"], boot=lambda: "other-boot"))
        self.fake.now = 50
        self.assertFalse(self.run_fake(["B"]))
        self.assertEqual(before, self.fake.launches)

    def test_original_start_receipt_prevents_reclocked_ledger(self):
        self.freeze([job("A"), job("B")]); self.approve()
        self.assertTrue(self.run_fake(["A"]))
        ledger = self.ledger()
        ledger["started_monotonic_s"] += 1
        ledger["deadline_monotonic_s"] += 1
        ledger["last_monotonic_s"] += 1
        self.fake.now += 2
        runner.write_json(self.output / "execution.json", ledger, exclusive=False)
        self.assertFalse(self.run_fake(["B"]))
        self.assertFalse((self.output / "jobs/B").exists())

    def test_completed_result_corruption_blocks_continuation(self):
        self.freeze([job("A"), job("B", deps=["A"])]); self.approve()
        self.assertTrue(self.run_fake(["A"]))
        with (self.output / "jobs/A/worker-result.json").open("ab") as stream:
            stream.write(b" ")
        self.assertFalse(self.run_fake(["B"]))
        self.assertFalse((self.output / "jobs/B").exists())

    def test_provisioned_refinement_unknown_and_duplicate_selections_rejected(self):
        self.freeze(); self.approve()
        for selected in (["R1-2ms"], ["unknown"], ["LF", "LF"], []):
            with self.subTest(selected=selected), self.assertRaises(ValueError):
                self.run_fake(selected)
        self.assertEqual(self.fake.launches, [])

    def test_changed_config_controller_revision_cannot_continue(self):
        self.freeze([job("A"), job("B")]); self.approve()
        self.assertTrue(self.run_fake(["A"]))
        source = self.root / "src/boulder_v1/__init__.py"
        source.write_text("# new controller\n")
        with self.assertRaisesRegex(ValueError, "inventory changed"):
            self.run_fake(["B"])
        self.assertFalse((self.output / "jobs/B").exists())

    def test_source_change_after_native_result_blocks_seal(self):
        self.freeze(); self.approve()
        def mutate(kind, name, path, record):
            if kind == "episode":
                (self.root / "src/boulder_v1/__init__.py").write_text("# changed during fake work\n")
            return record
        self.fake.on_finish = mutate
        self.assertFalse(self.run_fake())
        self.assertEqual(self.ledger()["state"], "failed_closed")
        self.assertFalse(self.report()["evidence_complete"])

    def test_unledgered_job_directory_and_active_lock_are_not_overwritten(self):
        self.freeze(); self.approve()
        (self.output / "jobs/LF").mkdir(parents=True)
        self.assertFalse(self.run_fake())
        self.assertEqual(self.fake.launches, [])
        (self.output / "execution.lock").touch()
        with self.assertRaises(FileExistsError):
            self.run_fake()
        self.assertTrue((self.output / "execution.lock").exists())

    def test_failed_offline_audit_never_seals_or_erases_physical_record(self):
        self.freeze(); self.approve()
        self.fake.records[("audit", None)] = {"ok": False}
        self.assertFalse(self.run_fake())
        self.assertEqual(self.ledger()["attempts"]["LF"]["state"], "complete")
        self.assertTrue(self.report()["records"][0]["result"]["physical_success"])
        self.assertEqual(self.ledger()["state"], "failed_closed")

    def test_two_workers_keep_independent_active_work_after_complete_source_negative(self):
        self.freeze([job("A"), job("B"), job("child", deps=["A"])]); self.approve()
        self.fake.negative.add("A")
        self.fake.delays.update({("episode", "A"): 12, ("episode", "B"): 20})
        completed = []
        def observe(kind, name, path, record):
            if kind == "episode":
                completed.append(name)
                if name == "A":
                    self.assertIn("B", self.ledger()["attempts"])
            return record
        self.fake.on_finish = observe
        self.assertTrue(self.run_fake())
        self.assertEqual(completed, ["A", "B"])
        self.assertEqual(set(self.ledger()["attempts"]), {"A", "B"})
        self.assertEqual(self.report()["records"][2]["state"], "BLOCKED_DEPENDENCY")

    def test_native_spawn_failure_spends_dispatch_without_retry(self):
        self.freeze([job("A"), job("B")]); self.approve()
        def fail(kind, name, path):
            if kind == "episode":
                raise OSError("synthetic spawn failure")
        self.fake.on_launch = fail
        self.assertFalse(self.run_fake())
        self.assertEqual(self.ledger()["attempts"]["A"]["state"], "unconfirmed")
        self.assertEqual(self.ledger()["attempts"]["A"]["wall_charged_s"], 1500)
        self.assertFalse((self.output / "jobs/B").exists())

    def test_corrupt_worker_envelope_cannot_certify_a_native_result(self):
        self.freeze(); self.approve()
        def corrupt(kind, name, path, record):
            if kind == "episode":
                runner.worker_result(path, record)
                envelope = runner.read_receipt(path.parent / "worker-result.json")
                envelope["request_sha256"] = "0" * 64
                runner.write_json(path.parent / "worker-result.json", envelope, exclusive=False)
                return None
            return record
        self.fake.on_finish = corrupt
        self.assertFalse(self.run_fake())
        self.assertIn("identity mismatch", self.report()["errors"][0])

    def test_model_drift_between_preflight_and_episode_cannot_qualify(self):
        self.freeze(); self.approve()
        self.fake.records[("episode", "LF")] = {"fixture_inputs": dict(model_xml_sha256="c" * 64, model_binary_sha256="b" * 64)}
        self.assertFalse(self.run_fake())
        self.assertIn("model differs", self.report()["errors"][0])

    def test_rehashed_approval_change_during_preflight_cannot_start_valid_worker(self):
        self.freeze(); self.approve()
        def change(kind, name, path, record):
            if kind == "preflight":
                self.approval["user_authorization_text"] = "Changed synthetic approval"
                self.approval_path.write_text(json.dumps(self.approval))
            return record
        self.fake.on_finish = change
        self.assertFalse(self.run_fake())
        self.assertIn("Approval changed", self.report()["errors"][0])
        self.assertEqual(self.ledger()["attempts"], {})

    def test_unconfirmed_crash_ledger_has_no_fresh_attempt_or_new_clock(self):
        self.freeze([job("A"), job("B")]); self.approve()
        self.assertTrue(self.run_fake(["A"]))
        ledger = self.ledger()
        ledger["state"] = "running"
        ledger["attempts"]["A"].update(state="dispatched", wall_reserved_s=1500)
        runner.write_json(self.output / "execution.json", ledger, exclusive=False)
        before = list(self.fake.launches)
        self.assertFalse(self.run_fake(["B"]))
        self.assertEqual(before, self.fake.launches)
        self.assertEqual(self.ledger()["attempts"]["A"]["wall_reserved_s"], 1500)

    def test_native_source_preflight_receipt_cannot_be_reused_for_other_job(self):
        self.freeze(); self.approve()
        self.fake.records[("preflight", "LF")] = {"request_sha256": runner.value_sha(job("different"))}
        self.assertFalse(self.run_fake())
        self.assertEqual(self.ledger()["attempts"], {})
        self.assertIn("Preflight request differs", self.report()["errors"][0])

    def test_completed_worker_is_collected_while_independent_static_preflight_is_running(self):
        self.freeze([job("A"), job("B")]); self.approve()
        self.fake.negative.add("A")
        self.fake.delays.update({("episode", "A"): 3, ("preflight", "B"): 4})
        self.fake.sleep = lambda seconds: setattr(self.fake, "now", self.fake.now + 400)
        self.assertTrue(self.run_fake())
        self.assertEqual(set(self.ledger()["attempts"]), {"A", "B"})
        self.assertLess(self.ledger()["attempts"]["A"]["wall_charged_s"], 1500)
        self.assertEqual(self.ledger()["state"], "sealed")

    def test_keyboard_interrupt_cannot_seal_unconfirmed_work(self):
        self.freeze(); self.approve()
        def interrupt(kind, name, path):
            if kind == "episode":
                raise KeyboardInterrupt("synthetic interruption")
        self.fake.on_launch = interrupt
        self.assertFalse(self.run_fake())
        self.assertIn("KeyboardInterrupt", self.report()["errors"][0])
        self.assertEqual(self.ledger()["attempts"]["LF"]["state"], "unconfirmed")
        self.assertFalse((self.output / "seals/0001.json").exists())

    def test_successful_seal_binds_report_ledger_and_audit_and_is_required_for_continuation(self):
        self.freeze([job("A"), job("B")]); self.approve()
        self.assertTrue(self.run_fake(["A"]))
        runner.verify_seal(self.output, self.ledger())
        path = self.output / "reports/0001.json"
        original = path.read_bytes()
        path.write_bytes(original + b" ")
        self.assertFalse(self.run_fake(["B"]))
        self.assertFalse((self.output / "jobs/B").exists())
        path.write_bytes(original)
        self.assertTrue(self.run_fake(["B"]))


class ResourceTests(Workspace):
    def test_worker_samples_self_every_check_but_parent_tree_failure_remains_fatal(self):
        ledger = dict(started_monotonic_s=0., deadline_monotonic_s=1e20, attempts={})
        with patch.object(runner, "self_rss", return_value=1024) as own, \
                patch.object(runner, "tree_rss", side_effect=AssertionError("No child tree scan")):
            budget = runner.WorkerCampaignBudget(ledger, runner.LIMIT_CEILINGS)
            budget.check(); budget.check()
        self.assertEqual(own.call_count, 2)
        self.assertEqual(budget.rss_observation_scope, "worker_self;parent_authoritative_campaign_tree")
        parent = runner.CampaignBudget(ledger, runner.LIMIT_CEILINGS, rss_sampler=lambda: 4294967297)
        with self.assertRaisesRegex(runner.BudgetExceeded, "PROCESS_TREE_RSS_LIMIT"):
            parent.check()
        with patch.object(runner, "self_rss", side_effect=OSError("unreadable self RSS")):
            child = runner.WorkerCampaignBudget(dict(started_monotonic_s=0., deadline_monotonic_s=1e20), runner.LIMIT_CEILINGS)
            with self.assertRaisesRegex(runner.BudgetExceeded, "RSS_SAMPLER_FAILED"):
                child.check()

    def test_future_contact_proposal_ceilings_do_not_modify_legacy_approval_limits(self):
        self.assertEqual(runner.LIMIT_CEILINGS, dict(max_attempts=12, max_wall_s=21600, workers=2,
            max_process_tree_rss_bytes=4294967296, episode_timeout_s=5400,
            publication_reserve_s=900, preflight_timeout_s=3600))
        self.assertEqual(runner.read_json(Path(runner.__file__).resolve().parents[1] /
            "configs/functional_climbing_qualification.json")["limits"], LEGACY_LIMITS)
        raw = config()
        raw["limits"]["episode_timeout_s"] = 5400
        self.assertIs(runner.validate_config(raw), raw)
        raw["limits"]["episode_timeout_s"] = 5401
        with self.assertRaisesRegex(ValueError, "episode_timeout_s"):
            runner.validate_config(raw)

    def test_new_episode_reservation_requires_3000_plus_original_publication_reserve(self):
        limits = dict(LEGACY_LIMITS)
        ledger = dict(started_monotonic_s=100., deadline_monotonic_s=14500., attempts={})
        budget = runner.CampaignBudget(ledger, limits, clock=self.fake.clock, rss_sampler=self.fake.sample)
        self.fake.now = 10600.
        self.assertTrue(budget.can_reserve())  # Exactly 3000 + 900 remain.
        self.fake.now += .001
        self.assertFalse(budget.can_reserve())
        self.fake.now = 7600.
        ledger["attempts"]["A"] = dict(state="dispatched", reserved_at_monotonic_s=7600., wall_reserved_s=3000.)
        self.assertTrue(budget.can_reserve())  # One pending reservation plus one fresh slot fits.
        ledger["attempts"]["B"] = dict(state="dispatched", reserved_at_monotonic_s=7600., wall_reserved_s=3000.)
        self.assertFalse(budget.can_reserve())
        self.assertEqual(ledger["deadline_monotonic_s"], 14500.)

    def test_confirmed_short_jobs_release_unused_3000_second_reservations_without_reclocking(self):
        self.freeze([job("A"), job("B")], change=lambda raw: raw["limits"].update(episode_timeout_s=3000, max_wall_s=4000))
        self.approve()
        def elapsed(kind, name, path):
            if kind == "episode":
                ledger = self.ledger()
                self.assertEqual(ledger["attempts"][name]["wall_reserved_s"], 3000)
                if name == "B":
                    self.assertEqual(ledger["attempts"]["A"]["wall_reserved_s"], 0)
                    self.assertEqual(ledger["attempts"]["A"]["wall_charged_s"], 10)
                self.fake.now += 10
        self.fake.on_launch = elapsed
        self.assertTrue(self.run_fake())
        ledger = self.ledger()
        self.assertEqual(set(ledger["attempts"]), {"A", "B"})
        self.assertTrue(all(e["wall_reserved_s"] == 0 and e["wall_charged_s"] == 10 for e in ledger["attempts"].values()))
        self.assertEqual(ledger["started_monotonic_s"], 100)
        self.assertEqual(ledger["deadline_monotonic_s"], 4100)
        self.assertEqual(ledger["publication_reserved_s"], 900)

    def test_pending_attempts_cannot_reserve_more_than_remaining_less_publication(self):
        ledger = dict(started_monotonic_s=100., deadline_monotonic_s=3100., attempts={})
        budget = runner.CampaignBudget(ledger, config()["limits"], clock=self.fake.clock, rss_sampler=self.fake.sample)
        self.assertTrue(budget.can_reserve())
        ledger["attempts"]["A"] = dict(state="dispatched", reserved_at_monotonic_s=100., wall_reserved_s=1500.)
        self.assertFalse(budget.can_reserve())
        self.fake.now += 100
        ledger["attempts"]["A"].update(state="complete", wall_reserved_s=0.)
        self.assertTrue(budget.can_reserve())

    def test_rss_failure_sticky_and_high_virtual_memory_irrelevant(self):
        ledger = dict(started_monotonic_s=100., deadline_monotonic_s=14500., attempts={})
        budget = runner.CampaignBudget(ledger, dict(runner.LIMIT_CEILINGS), clock=self.fake.clock, rss_sampler=self.fake.sample)
        budget.check()
        self.fake.rss = 4294967297
        with self.assertRaisesRegex(runner.BudgetExceeded, "PROCESS_TREE_RSS"):
            budget.check()
        self.fake.rss = 1
        with self.assertRaises(runner.BudgetExceeded):
            budget.check()
        self.assertEqual(ledger["peak_process_tree_rss_bytes"], 4294967297)

    def test_sampler_failure_and_clock_regression_fail_closed(self):
        ledger = dict(started_monotonic_s=100., deadline_monotonic_s=14500., attempts={})
        def fail():
            raise OSError("no RSS")
        budget = runner.CampaignBudget(ledger, dict(runner.LIMIT_CEILINGS), clock=self.fake.clock, rss_sampler=fail)
        with self.assertRaisesRegex(runner.BudgetExceeded, "RSS_SAMPLER_FAILED"):
            budget.check()
        self.fake.now = 99
        budget = runner.CampaignBudget(ledger, dict(runner.LIMIT_CEILINGS), clock=self.fake.clock, rss_sampler=self.fake.sample)
        with self.assertRaisesRegex(runner.BudgetExceeded, "clock"):
            budget.check()

    def test_episode_deadline_charges_full_reserved_unknown_work_and_cleans_processes(self):
        self.freeze([job("A"), job("B")]); self.approve()
        self.fake.delays[("episode", "A")] = 5
        def expire(kind, name, path):
            if kind == "episode":
                self.fake.now += 1500
        self.fake.on_launch = expire
        self.assertFalse(self.run_fake())
        self.assertIn("EPISODE_WALL_LIMIT", self.report()["errors"][0])
        self.assertEqual(self.ledger()["attempts"]["A"]["wall_charged_s"], 1500)
        self.assertTrue(all(p.cleaned for p in self.fake.processes))

    def test_rss_cap_after_spawn_stops_before_more_native_dispatch(self):
        self.freeze([job("A"), job("B")]); self.approve()
        def exceed(kind, name, path):
            if kind == "episode":
                self.fake.rss = 4294967297
        self.fake.on_launch = exceed
        self.assertFalse(self.run_fake())
        self.assertIn("RSS_LIMIT", self.report()["errors"][0])
        self.assertEqual(set(self.ledger()["attempts"]), {"A"})
        self.assertTrue(all(p.cleaned for p in self.fake.processes))

    def test_preflight_timeout_spends_wall_but_no_native_attempt(self):
        self.freeze(); self.approve()
        self.fake.delays[("preflight", "LF")] = 100
        self.fake.sleep = lambda seconds: setattr(self.fake, "now", self.fake.now + 1801)
        self.assertFalse(self.run_fake())
        self.assertIn("PREFLIGHT_TIMEOUT", self.report()["errors"][0])
        self.assertEqual(self.ledger()["attempts"], {})

    def test_preflight_exit_at_timeout_is_not_accepted_as_fast_completion(self):
        self.freeze(); self.approve()
        def slow(kind, name, path, record):
            if kind == "preflight":
                self.fake.now += 1800
            return record
        self.fake.on_finish = slow
        self.assertFalse(self.run_fake())
        self.assertIn("PREFLIGHT_TIMEOUT", self.report()["errors"][0])
        self.assertEqual(self.ledger()["attempts"], {})

    def test_hash_safe_points_stop_before_later_dispatch(self):
        self.freeze(); self.approve()
        original = runner.verify_manifest
        calls = []
        def verify(directory, budget=None):
            calls.append(budget is not None)
            if budget is not None:
                self.fake.now += 13500
            return original(directory, budget)
        with patch.object(runner, "verify_manifest", side_effect=verify):
            self.assertFalse(self.run_fake())
        self.assertIn(True, calls)
        self.assertEqual(self.ledger()["attempts"], {})

    def test_publication_phase_has_its_own_bounded_reserve_without_extending_global_deadline(self):
        self.freeze(); self.approve()
        def slow(kind, name, path, record):
            if kind == "audit":
                self.fake.now += 900
            return record
        self.fake.on_finish = slow
        self.assertFalse(self.run_fake())
        self.assertEqual(self.ledger()["deadline_monotonic_s"], 14500)
        self.assertEqual(self.ledger()["state"], "failed_closed")

    def test_expensive_preflight_or_hash_does_not_get_a_fresh_campaign_clock(self):
        self.freeze(); self.approve()
        def costly(kind, name, path, record):
            if kind == "preflight":
                self.fake.now += 13501
            return record
        self.fake.on_finish = costly
        self.assertFalse(self.run_fake())
        self.assertIn("CUMULATIVE_WALL_LIMIT", self.report()["errors"][0])
        self.assertEqual(self.ledger()["attempts"], {})

    def test_insufficient_full_episode_reservation_blocks_without_dispatch(self):
        self.freeze(); self.approve()
        self.assertTrue(self.run_fake(["LF"]))
        ledger = self.ledger()
        # A direct budget test retains the immutable campaign deadline.
        self.fake.now = ledger["deadline_monotonic_s"] - 900 - 1499
        budget = runner.CampaignBudget(ledger, self.configuration["limits"], clock=self.fake.clock, rss_sampler=self.fake.sample)
        self.assertFalse(budget.can_reserve())

    def test_slow_dispatch_fsync_is_spent_without_process_start(self):
        self.freeze(); self.approve()
        original = runner.write_json
        def slow(path, value, **kwargs):
            original(path, value, **kwargs)
            if Path(path).name == "dispatch.json":
                self.fake.now += 1500
        with patch.object(runner, "write_json", side_effect=slow):
            self.assertFalse(self.run_fake())
        self.assertEqual([k for kind, k in self.fake.launches if kind == "episode"], [])
        self.assertEqual(self.ledger()["attempts"]["LF"]["state"], "unconfirmed")

    def test_slow_completion_fsync_cannot_disable_active_episode_deadline(self):
        self.freeze([job("A"), job("B")]); self.approve()
        original = runner.write_json
        def slow(path, value, **kwargs):
            original(path, value, **kwargs)
            if Path(path).name == "execution.json" and value.get("attempts", {}).get("A", {}).get("state") == "complete":
                self.fake.now += 1500
        with patch.object(runner, "write_json", side_effect=slow):
            self.assertFalse(self.run_fake())
        self.assertIn("EPISODE_WALL_LIMIT", self.report()["errors"][0])
        self.assertFalse((self.output / "jobs/B").exists())
        self.assertEqual(self.ledger()["state"], "failed_closed")

    def test_publication_overrun_preserves_failure_receipt_without_successful_ledger(self):
        self.freeze(); self.approve()
        original = runner.write_json
        def slow(path, value, **kwargs):
            original(path, value, **kwargs)
            if Path(path).parent.name == "reports" and Path(path).name == "0001.json":
                self.fake.now += 14401
        with patch.object(runner, "write_json", side_effect=slow):
            self.assertFalse(self.run_fake())
        self.assertEqual(self.ledger()["state"], "failed_closed")
        failure = runner.read_receipt(self.output / "reports/0001-publication-failure.json")
        self.assertFalse(failure["complete"])
        self.assertIn("Publication failed", failure["errors"][-1])
        self.assertFalse((self.output / "execution.lock").exists())

    def test_cleanup_failure_still_releases_only_own_lock(self):
        self.freeze(); self.approve()
        self.fake.delays[("episode", "LF")] = 1
        self.fake.on_launch = lambda kind, name, path: setattr(self.fake, "rss", 4294967297) if kind == "episode" else None
        def cleanup(process):
            process.cleaned = True
            raise OSError("synthetic cleanup failure")
        self.assertFalse(self.run_fake(cleanup=cleanup))
        self.assertFalse((self.output / "execution.lock").exists())


class HelperBoundaryTests(Workspace):
    def test_static_and_audit_modes_use_only_fake_isolated_workers(self):
        self.freeze()
        arguments = self.fake.arguments(); arguments.pop("boot")
        results = runner.static_campaign(self.output, **arguments)
        self.assertTrue(results[0]["result"]["native_dispatch_ready"])
        results = runner.static_campaign(self.output, audit=True, **arguments)
        self.assertTrue(results[0]["result"]["ok"])
        self.assertEqual([kind for kind, _ in self.fake.launches], ["preflight", "audit"])
        self.assertFalse((self.output / "execution.json").exists())

    def test_preflight_requires_literal_release_and_model_request_hashes(self):
        for receipt in (dict(complete=True), dict(complete=True, native_dispatch_ready=1),
                        dict(complete=True, native_dispatch_ready=True), dict(complete=False, native_dispatch_ready=False)):
            with self.subTest(receipt=receipt), self.assertRaises(ValueError):
                runner.preflight_ready(receipt)
        self.assertFalse(runner.preflight_ready(dict(complete=True, native_dispatch_ready=False, classification=None)))
        for counter in (1, True):
            with self.assertRaises(ValueError):
                runner.preflight_ready(dict(complete=True, native_dispatch_ready=False, native_steps=counter))

    def test_native_worker_without_approval_is_rejected_before_helper_import(self):
        self.freeze()
        request = runner.worker_request(self.output / "jobs/LF", "episode", self.manifest_sha, job=self.configuration["jobs"][0])
        with patch.object(runner, "install_worker_fences", side_effect=AssertionError("No guard/helper setup")), \
                patch.object(runner.importlib, "import_module", side_effect=AssertionError("No helper import")), \
                self.assertRaisesRegex(ValueError, "approved ledger"):
            runner.run_worker("episode", request)
        self.assertFalse((request.parent / "attempt.json").exists())

    def test_static_worker_installs_guards_before_lazy_helper_import(self):
        self.freeze()
        request = runner.worker_request(self.output / "preflight/test", "preflight", self.manifest_sha, job=self.configuration["jobs"][0])
        events = []
        helper = SimpleNamespace(__file__=str(self.root / "scripts/functional_climbing_support.py"))
        def preflight(declared, *, output, budget, baseline_only, released_dependencies, controller_source_sha256):
            events.append("helper"); self.assertIsNone(output)
            self.assertFalse(baseline_only)
            self.assertEqual(released_dependencies, {})
            return dict(complete=True, native_dispatch_ready=False, classification=None, controller_source_sha256=controller_source_sha256)
        helper.preflight_job = preflight
        def install(kind):
            events.append("guards"); return SimpleNamespace(violations=[])
        def load(name):
            self.assertEqual(events, ["guards"])
            events.append("import"); return helper
        def git():
            self.assertNotIn("guards", events, "No git subprocess after worker fencing")
            return "c" * 40
        with patch.object(runner, "install_worker_fences", side_effect=install), \
                patch.object(runner.importlib, "import_module", side_effect=load), \
                patch.object(runner, "git_commit", side_effect=git), patch.object(runner, "tree_rss", return_value=1024):
            # Replace the constructor default sampler without touching psutil.
            original = runner.CampaignBudget
            with patch.object(runner, "WorkerCampaignBudget", side_effect=lambda ledger, limits: original(ledger, limits, rss_sampler=lambda: 1024)):
                self.assertEqual(runner.run_worker("preflight", request), 0)
        self.assertEqual(events, ["guards", "import", "helper"])
        self.assertFalse(runner.load_worker_result(request)["native_dispatch_ready"])

    def test_caught_guard_violation_cannot_publish_worker_success(self):
        self.freeze()
        request = runner.worker_request(self.output / "preflight/test", "preflight", self.manifest_sha, job=self.configuration["jobs"][0])
        state = SimpleNamespace(violations=[])
        def helper_call(*args, **kwargs):
            state.violations.append("caught synthetic native attempt")
            return dict(complete=True, native_dispatch_ready=False, controller_source_sha256=kwargs["controller_source_sha256"])
        helper = SimpleNamespace(__file__=str(self.root / "scripts/functional_climbing_support.py"), preflight_job=helper_call)
        original = runner.CampaignBudget
        with patch.object(runner, "install_worker_fences", return_value=state), \
                patch.object(runner.importlib, "import_module", return_value=helper), \
                patch.object(runner, "WorkerCampaignBudget", side_effect=lambda ledger, limits: original(ledger, limits, rss_sampler=lambda: 1024)), \
                self.assertRaisesRegex(ValueError, "Sticky"):
            runner.run_worker("preflight", request)
        self.assertFalse((request.parent / "worker-result.json").exists())

    def test_authorized_worker_reverifies_dispatch_before_import_and_calls_only_fake_helper(self):
        from scripts import run_reliability_tests as fences
        self.freeze(); self.approve()
        original_budget = runner.CampaignBudget
        helper = SimpleNamespace(__file__=str(self.root / "scripts/functional_climbing_support.py"))
        events = []
        def episode(declared, output, manifest, budget=None):
            self.assertTrue((output / "attempt.json").exists())
            events.append("fake-helper")
            return self.fake.save_episode(output, dict(complete=True, physical_success=False, qualification_passed=False,
                job=declared, fixture_inputs=fixture_inputs(declared), controller_source_sha256=manifest["controller_source_sha256"]))
        helper.run_episode = episode
        def finish(kind, name, path, record):
            if kind != "episode":
                return record
            before_fences = list(sys.meta_path)
            def load(module):
                self.assertTrue((path.parent / "attempt.json").is_file())
                entry = self.ledger()["attempts"][name]
                self.assertEqual(entry["state"], "dispatched")
                dispatch = runner.read_receipt(path.parent / "dispatch.json")
                self.assertEqual(dispatch["worker_request_sha256"], runner.file_sha(path))
                self.assertEqual(dispatch["approval_sha256"], runner.file_sha(self.approval_path))
                if module.startswith("mujoco"):
                    self.assertEqual(sys.meta_path, before_fences)
                    events.append(module)
                    return SimpleNamespace()  # Never import a real native module.
                self.assertEqual(module, "scripts.functional_climbing_support")
                self.assertIsInstance(sys.meta_path[0], fences.ImportFence)
                self.assertEqual(events[-2:], ["io", "children"])
                events.append("helper-import")
                return helper
            with patch.object(runner, "boot_id", return_value="boot-A"), \
                    patch.object(runner.time, "monotonic", side_effect=self.fake.clock), \
                    patch.object(runner, "WorkerCampaignBudget", side_effect=lambda ledger, limits, **kw:
                        original_budget(ledger, limits, clock=self.fake.clock, rss_sampler=self.fake.sample)), \
                    patch.object(sys, "meta_path", list(sys.meta_path)), \
                    patch.object(fences, "install_io_fence", side_effect=lambda state: events.append("io")), \
                    patch.object(fences, "guard_child_processes", side_effect=lambda state: events.append("children")), \
                    patch.object(fences, "install_guards", side_effect=AssertionError("Not a static worker")), \
                    patch.object(runner.importlib, "import_module", side_effect=load):
                self.assertEqual(runner.run_worker("episode", path), 0)
            return None  # The fake worker already wrote its own envelope.
        self.fake.on_finish = finish
        self.assertTrue(self.run_fake())
        self.assertEqual(events, ["mujoco", "mujoco._functions", "mujoco.rollout", "mujoco._rollout",
                                  "io", "children", "helper-import", "fake-helper"])
        self.assertFalse(self.report()["records"][0]["result"]["physical_success"])

    def test_worker_preflight_and_approval_checks_precede_any_helper_or_attempt(self):
        self.freeze(); self.approve()
        def before(kind, name, path):
            if kind != "episode":
                return
            dispatch = runner.read_receipt(path.parent / "dispatch.json")
            dispatch["worker_request_sha256"] = "0" * 64
            runner.write_json(path.parent / "dispatch.json", dispatch, exclusive=False)
            original = runner.CampaignBudget
            with patch.object(runner, "boot_id", return_value="boot-A"), \
                    patch.object(runner.time, "monotonic", side_effect=self.fake.clock), \
                    patch.object(runner, "WorkerCampaignBudget", side_effect=lambda ledger, limits:
                        original(ledger, limits, clock=self.fake.clock, rss_sampler=self.fake.sample)), \
                    patch.object(runner, "install_worker_fences", side_effect=AssertionError("Too early")), \
                    patch.object(runner.importlib, "import_module", side_effect=AssertionError("No unverified import")), \
                    self.assertRaisesRegex(ValueError, "write-ahead"):
                runner.run_worker("episode", path)
            self.assertFalse((path.parent / "attempt.json").exists())
            raise OSError("Stop fake launch after rejected child verification")
        self.fake.on_launch = before
        self.assertFalse(self.run_fake())

    def test_audit_import_fence_blocks_native_actors_and_fences_subprocesses(self):
        from scripts import run_reliability_tests as fences
        events = []
        prior = list(sys.meta_path)
        self.addCleanup(lambda: sys.meta_path.__setitem__(slice(None), prior))
        with patch.object(fences, "install_io_fence", side_effect=lambda state: events.append("io")), \
                patch.object(fences, "guard_child_processes", side_effect=lambda state: events.append("children")):
            state = runner.install_worker_fences("audit")
        self.assertEqual(events, ["io", "children"])
        fence = sys.meta_path[0]
        for module in ("mujoco", "torch", "stable_baselines3"):
            with self.assertRaises(fences.NonphysicalViolation):
                fence.find_spec(module)
        self.assertEqual(len(state.violations), 3)


class GenerationTests(Workspace):
    def setUp(self):
        super().setUp()
        for name in ("schema", "mjcf_builder", "runtime", "grasp", "fatigue", "support", "static_state", "single_hand", "foot_planning"):
            (self.root / "src/boulder_v1" / f"{name}.py").write_text("# frozen physical source\n")
        self.commit, self.clean = "c" * 40, True
        self.real_committed = runner.committed_producer
        self.enterContext(patch.object(runner, "git_commit", side_effect=lambda: self.commit))
        def committed():
            runner.require(self.clean, "Refreeze requires a committed clean working tree")
            return self.commit
        self.enterContext(patch.object(runner, "committed_producer", side_effect=committed))
        self.fake.on_finish = self.evidence

    def evidence(self, kind, name, path, record):
        if kind != "episode":
            return record
        request = runner.read_receipt(path)
        folder = path.parent
        if not (folder / "attempt.json").exists():
            runner.write_json(folder / "attempt.json", dict(job_sha256=request["job_sha256"], manifest_sha256=request["manifest_sha256"]))
        (folder / "model.xml").write_text(XML)
        (folder / "trajectory.npz").write_bytes(b"synthetic non-numerical recording")
        runner.write_json(folder / "record.json", dict(synthetic=True))
        record.update(moves=[], artifacts_sha256={n: runner.file_sha(folder / n) for n in ("model.xml", "trajectory.npz", "record.json")})
        runner.write_json(folder / "functional-evidence.json", record)
        return runner.read_receipt(folder / "functional-evidence.json")

    def prepare(self, *, negative=True, revisions=True):
        self.freeze([job("A"), job("B", deps=["A"])])
        self.approve()
        if revisions:
            self.approval.update(controller_revisions_authorized=True, max_refinement_attempts=4)
            self.approval_path.write_text(json.dumps(self.approval))
        if negative:
            self.fake.negative.add("A")
        self.assertTrue(self.run_fake(["A"]))

    def worker_helper(self, kind, path, helper):
        original = runner.CampaignBudget
        with patch.object(runner, "boot_id", return_value="boot-A"), \
                patch.object(runner.time, "monotonic", side_effect=self.fake.clock), \
                patch.object(runner, "WorkerCampaignBudget", side_effect=lambda ledger, limits, **kw:
                    original(ledger, limits, clock=self.fake.clock, rss_sampler=self.fake.sample)), \
                patch.object(runner, "install_worker_fences", return_value=SimpleNamespace(violations=[])), \
                patch.object(runner.importlib, "import_module", return_value=helper), \
                patch.object(runner, "discover_render_tools", return_value=self.fake.tools), patch.dict(os.environ):
            return runner.run_worker(kind, path)

    def raw_helper(self):
        return SimpleNamespace(__file__=str(self.root / "scripts/functional_climbing_support.py"),
            _audit_trajectory=lambda *args: None,
            qualify_episode=lambda record: dict(complete=True, success=record["qualification_passed"]))

    def preflight_request(self, name="B"):
        manifest = runner.verify_manifest(self.output)
        ledger = self.ledger()
        ledger["state"] = "running"
        runner.write_ledger(self.output, ledger, manifest)
        declared = next(j for j in manifest["config"]["jobs"] if j["id"] == name)
        path = runner.worker_request(self.output / "preflight/manual", "preflight",
            runner.file_sha(runner.manifest_path(self.output, manifest)), job=declared,
            approval_path=self.approval_path, approval_sha=runner.file_sha(self.approval_path))
        return declared, path

    def test_approved_setup_collects_all_root_baselines_before_first_native_dispatch(self):
        self.prepare()
        self.assertEqual([key for kind, key in self.fake.launches if kind == "baseline"], ["A", "B"])
        first = next(i for i, (kind, _) in enumerate(self.fake.launches) if kind == "episode")
        self.assertTrue(all(kind != "baseline" for kind, _ in self.fake.launches[first:]))
        self.assertEqual(set(self.ledger()["attempts"]), {"A"})
        binding = runner.read_receipt(self.output / "physical-bindings/B.json")
        baseline = runner.load_worker_result(Path(binding["preflight_path"]).parent / "worker-request.json")
        self.assertTrue(baseline["baseline_only"])
        self.assertFalse(baseline["native_dispatch_ready"])
        self.assertEqual(baseline["native_steps"], 0)
        self.publish()  # No standalone full static preflight or B success was needed.

    def test_preflight_receives_audited_current_controller_raw_parent(self):
        self.prepare(negative=False)
        declared, path = self.preflight_request()
        helper = self.raw_helper()
        seen = []
        def preflight(job, *, output, budget, baseline_only, released_dependencies, controller_source_sha256):
            self.assertFalse(baseline_only)
            self.assertEqual(set(released_dependencies), {"A"})
            self.assertEqual(released_dependencies["A"]["job"]["id"], "A")
            self.assertIs(budget.released_dependencies, released_dependencies)
            self.assertEqual(released_dependencies["A"]["controller_source_sha256"], controller_source_sha256)
            seen.append(job["id"])
            return dict(complete=True, native_dispatch_ready=True, request_sha256=runner.value_sha(job),
                controller_source_sha256=controller_source_sha256, model_xml_sha256=XML_SHA,
                model_binary_sha256="b" * 64, fixture_inputs=fixture_inputs(job))
        helper.preflight_job = preflight
        self.assertEqual(self.worker_helper("preflight", path, helper), 0)
        self.assertEqual(seen, [declared["id"]])

    def test_refinement_alias_releases_role_without_renaming_raw_episode(self):
        self.prepare(); self.publish()
        self.assertTrue(self.run_fake(["R1-2ms"]))
        _, path = self.preflight_request()
        helper = self.raw_helper()
        def preflight(job, *, released_dependencies, **kwargs):
            self.assertEqual(set(released_dependencies), {"A"})
            self.assertEqual(released_dependencies["A"]["job"]["id"], "R1-2ms")
            self.assertEqual(released_dependencies["A"]["job"]["qualification_role"], "A")
            return dict(complete=True, native_dispatch_ready=False, controller_source_sha256=kwargs["controller_source_sha256"])
        helper.preflight_job = preflight
        self.assertEqual(self.worker_helper("preflight", path, helper), 0)

    def test_unverified_truthy_parent_summary_is_not_released_to_preflight(self):
        self.prepare(negative=False)
        _, path = self.preflight_request()
        helper = self.raw_helper()
        helper.qualify_episode = lambda record: dict(complete=True, success=False)
        helper.preflight_job = lambda *a, **k: self.fail("Unaudited success must not reach planning")
        with self.assertRaisesRegex(ValueError, "qualification differs"):
            self.worker_helper("preflight", path, helper)

    def test_old_controller_parent_is_not_released_to_preflight(self):
        self.prepare(negative=False); self.publish()
        _, path = self.preflight_request()
        helper = self.raw_helper()
        def preflight(job, *, released_dependencies, **kwargs):
            self.assertEqual(released_dependencies, {})
            return dict(complete=True, native_dispatch_ready=False, controller_source_sha256=kwargs["controller_source_sha256"])
        helper.preflight_job = preflight
        self.assertEqual(self.worker_helper("preflight", path, helper), 0)

    def test_seed_only_native_evidence_mutation_cannot_qualify(self):
        self.prepare()
        self.publish()
        inputs = fixture_inputs(self.child_config()["jobs"][-1])
        inputs["seed_qpos"][0] += .01
        self.fake.records[("episode", "R1-2ms")] = dict(fixture_inputs=inputs)
        self.assertFalse(self.run_fake(["R1-2ms"]))
        report = self.report(2)
        self.assertFalse(report["evidence_complete"])
        self.assertIn("fixture differs", report["errors"][0])
        self.assertEqual(self.ledger()["attempts"]["R1-2ms"]["state"], "unconfirmed")

    def test_standalone_preflight_after_deadline_cannot_launch_or_create_clock(self):
        self.prepare()
        before = (self.output / "execution.json").read_bytes()
        launches = list(self.fake.launches)
        self.fake.now = 14500
        with self.assertRaises(runner.BudgetExceeded):
            runner.static_campaign(self.output, **self.fake.arguments())
        self.assertEqual(launches, self.fake.launches)
        self.assertEqual((self.output / "execution.json").read_bytes(), before)

    def test_standalone_preflight_reuses_original_clock_and_reservations(self):
        self.prepare()
        before = (self.output / "execution.json").read_bytes()
        self.fake.now = 500
        runner.static_campaign(self.output, **self.fake.arguments())
        reports = list(self.output.glob("preflight-*/report.json"))
        self.assertEqual(len(reports), 1)
        report = runner.read_receipt(reports[0])
        self.assertEqual(report["scope"], "original_campaign_preflight")
        self.assertEqual(report["deadline_monotonic_s"], 14500)
        self.assertEqual((self.output / "execution.json").read_bytes(), before)

    def test_standalone_pending_episode_reservation_cannot_be_discarded(self):
        self.prepare()
        ledger = self.ledger()
        ledger["state"] = "running"
        ledger["attempts"]["A"].update(state="dispatched", wall_reserved_s=1500)
        runner.write_json(self.output / "execution.json", ledger, exclusive=False)
        self.fake.now = 1600
        before = list(self.fake.launches)
        with self.assertRaisesRegex(runner.BudgetExceeded, "EPISODE_WALL_LIMIT"):
            runner.static_campaign(self.output, **self.fake.arguments())
        self.assertEqual(before, self.fake.launches)
        self.assertEqual(self.ledger()["attempts"]["A"]["wall_reserved_s"], 1500)

    def test_expired_standalone_worker_refuses_helper_import(self):
        self.prepare()
        path = runner.worker_request(self.output / "preflight/expired", "preflight", self.manifest_sha,
                                     job=self.configuration["jobs"][1])
        self.fake.now = 14500
        helper = SimpleNamespace(__file__=str(self.root / "scripts/functional_climbing_support.py"),
                                 preflight_job=lambda *a, **k: self.fail("Expired preflight"))
        with self.assertRaises(runner.BudgetExceeded):
            self.worker_helper("preflight", path, helper)

    def test_late_offline_audit_is_explicit_diagnostic_not_campaign_seal(self):
        self.prepare()
        before = (self.output / "execution.json").read_bytes()
        self.fake.now = 14501
        runner.static_campaign(self.output, audit=True, **self.fake.arguments())
        path, = self.output.glob("audit-*/report.json")
        report = runner.read_receipt(path)
        self.assertEqual(report["scope"], "offline_integrity_diagnostic_not_campaign_seal")
        self.assertFalse(report["campaign_seal"])
        self.assertEqual((self.output / "execution.json").read_bytes(), before)

    def child_config(self, *, refinement=True):
        raw = copy.deepcopy(self.configuration)
        if refinement:
            revised = copy.deepcopy(raw["jobs"][0])
            revised.update(id="R1-2ms", qualification_role="A")
            revised["foot_path"]["lift_s"] = 9.
            raw["jobs"].append(revised)
            raw["provisioned_refinement_slots"].remove("R1-2ms")
        return raw

    def prepare_bootstrap_failure(self):
        (self.root / "scripts/run_reliability_tests.py").write_text("# frozen import fence\n")
        self.freeze([job("A"), job("B", deps=["A"])])
        self.approve()
        self.approval.update(controller_revisions_authorized=True, max_refinement_attempts=4)
        self.approval_path.write_text(json.dumps(self.approval))
        def dispatch(kind, name, path):
            if kind == "episode":
                request = runner.read_receipt(path)
                runner.write_json(path.parent / "attempt.json", dict(job_sha256=request["job_sha256"], manifest_sha256=request["manifest_sha256"]))
                path.with_suffix(".log").write_text("synthetic exact pre-model import failure\n")
                self.fake.now += 4
        self.fake.on_launch = dispatch
        self.fake.on_finish = lambda kind, name, path, record: None if kind == "episode" else record
        self.fake.exitcodes[("episode", "A")] = 1
        self.assertFalse(self.run_fake(["A"]))
        self.fake.on_launch, self.fake.on_finish = None, self.evidence
        self.fake.exitcodes.clear()
        folder = self.output / "jobs/A"
        old = self.ledger()
        sources = {p: self.manifest["files_sha256"][p] for p in runner.BOOTSTRAP_FAILURE["sources_sha256"]}
        frozen = dict(manifest_sha256=self.manifest_sha, ledger_sha256=runner.file_sha(self.output / "execution.json"),
            log_sha256=runner.file_sha(folder / "worker-request.log"), producer_git=self.commit, job_id="A", sources_sha256=sources)
        self.enterContext(patch.object(runner, "BOOTSTRAP_FAILURE", frozen))
        self.enterContext(patch.object(runner, "require_campaign_inactive"))
        bindings = {str(p): runner.file_sha(p) for p in (self.output / "manifest.json", self.output / "execution.json",
            self.output / "campaign-start.json", self.approval_path, folder / "worker-request.log", folder / "worker-request.json",
            folder / "dispatch.json", folder / "attempt.json", Path(old["attempts"]["A"]["preflight_path"]))}
        self.bootstrap_audit = self.output / "bootstrap-audit.json"
        runner.write_json(self.bootstrap_audit, dict(format_version="functional_climbing_bootstrap_audit_v1",
            classification="audited_bootstrap_class", bindings_sha256=bindings, entry_sha256=runner.value_sha(old["attempts"]["A"]),
            source_sha256=sources, producer_git=self.commit, integration_steps=0, model_initialized=False, session_initialized=False))
        self.repair_config = self.root / "configs/repair.json"
        self.repair_config.write_text(json.dumps(self.child_config()))
        (self.root / "tests/test_functional_climbing_runner.py").write_text("# committed harness repair\n")
        self.commit = "d" * 40
        return old

    def repair_bootstrap(self):
        return runner.refreeze_campaign(self.output, self.repair_config, repair_bootstrap=True,
            bootstrap_audit=self.bootstrap_audit, bootstrap_audit_sha256=runner.file_sha(self.bootstrap_audit),
            clock=self.fake.clock, rss_sampler=self.fake.sample, boot=lambda: "boot-A")

    def test_bootstrap_recovery_preserves_failure_charge_clock_and_all_old_hashes(self):
        old = self.prepare_bootstrap_failure()
        hashes = {p: runner.file_sha(p) for p in self.output.rglob("*") if p.is_file() and p.name != "execution.json"}
        child = self.repair_bootstrap()
        ledger = self.ledger()
        runner.verify_seal(self.output, ledger)
        self.assertEqual(ledger["attempts"], old["attempts"])
        recovery, = ledger["administrative_recoveries"]
        self.assertEqual(recovery["nonrefundable_wall_debit_s"], 1496)
        self.assertEqual(runner.file_sha(Path(recovery["old_ledger_path"])), recovery["old_ledger_sha256"])
        self.assertEqual(old, runner.read_receipt(recovery["old_ledger_path"]))
        self.assertEqual(hashes, {p: runner.file_sha(p) for p in hashes})
        self.assertEqual(ledger["deadline_monotonic_s"], old["deadline_monotonic_s"])
        proof = runner.generation_audit(self.output, child, self.raw_helper())
        self.assertTrue(proof["ok"])
        self.assertFalse(proof["physical_evidence_complete"])
        self.assertEqual(proof["records"][0]["classification"], "UNCONFIRMED_SPENT")
        self.assertFalse(runner.role_ready(child["config"]["jobs"][1], {}, ledger, child))
        forged = {"A": dict(complete=True, physical_success=True, qualification_passed=True)}
        self.assertFalse(runner.role_ready(child["config"]["jobs"][1], forged, ledger, child))
        self.assertTrue(self.run_fake(["B"]))
        self.assertEqual(set(self.ledger()["attempts"]), {"A"})
        self.assertEqual(self.report(2)["records"][0]["state"], "UNCONFIRMED_SPENT")
        self.assertTrue(self.run_fake(["R1-2ms", "B"]))
        self.assertEqual([k for kind, k in self.fake.launches if kind == "episode"], ["A", "R1-2ms", "B"])
        runner.verify_manifest(self.output)
        (self.root / "src/boulder_v1/foot_planning.py").write_text("# stale producer\n")
        with self.assertRaisesRegex(ValueError, "inventory changed"):
            runner.verify_manifest(self.output)

    def test_bootstrap_recovery_rejects_wrong_log_source_proof_and_post_init_artifacts(self):
        self.prepare_bootstrap_failure()
        cases = [(self.output / "jobs/A/worker-request.log", b"crash after initialization\n"),
                 (self.bootstrap_audit, b"{}\n"), (self.output / "jobs/A/worker-result.json", b"{}\n"),
                 (self.output / "jobs/A/model.xml", b"<mujoco/>"),
                 (self.output / "jobs/A/functional-evidence.json", b"{}\n")]
        for path, data in cases:
            before = path.read_bytes() if path.exists() else None
            path.write_bytes(data)
            with self.subTest(path=path), self.assertRaises((ValueError, KeyError)):
                self.repair_bootstrap()
            path.unlink() if before is None else path.write_bytes(before)
        with patch.dict(runner.BOOTSTRAP_FAILURE, producer_git="e" * 40), self.assertRaises(ValueError):
            self.repair_bootstrap()
        original_proof = runner.read_receipt(self.bootstrap_audit)
        for change in (dict(integration_steps=1), dict(integration_steps=False), dict(model_initialized=True),
                       dict(session_initialized=True), dict(source_sha256={})):
            runner.write_json(self.bootstrap_audit, {**original_proof, **change}, exclusive=False)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "does not prove"):
                self.repair_bootstrap()
        runner.write_json(self.bootstrap_audit, original_proof, exclusive=False)
        source = self.root / "src/boulder_v1/foot_planning.py"
        source.write_text("# controller edits prohibited during bootstrap recovery\n")
        with self.assertRaisesRegex(ValueError, "ALL physical sources"):
            self.repair_bootstrap()

    def test_bootstrap_recovery_debit_and_spent_charge_cannot_be_refunded(self):
        self.prepare_bootstrap_failure(); self.repair_bootstrap()
        pristine = self.ledger()
        for change in (lambda l: l["administrative_recoveries"][0].update(nonrefundable_wall_debit_s=0),
                       lambda l: l.update(administrative_recoveries=[]),
                       lambda l: l["attempts"]["A"].update(wall_charged_s=0)):
            ledger = copy.deepcopy(pristine); change(ledger)
            with self.assertRaises(ValueError):
                runner.validate_ledger(ledger, runner.verify_manifest(self.output), self.manifest_sha,
                    runner.file_sha(self.approval_path), "boot-A", self.fake.now)
        budget = runner.CampaignBudget(pristine, self.configuration["limits"], clock=self.fake.clock, rss_sampler=self.fake.sample)
        self.fake.now = runner.effective_deadline(pristine) - 900 - 1499
        self.assertFalse(budget.can_reserve())
        self.fake.now = runner.effective_deadline(pristine)
        with self.assertRaises(runner.BudgetExceeded):
            budget.check(publication=True)

    def publish(self, raw=None, *, controller=True):
        self.refinement_path = self.root / "configs/refinement.json"
        self.refinement_path.write_text(json.dumps(raw or self.child_config()))
        if controller:
            (self.root / "src/boulder_v1/foot_planning.py").write_text("# committed controller bug fix\n")
        self.commit = "d" * 40
        return runner.refreeze_campaign(self.output, self.refinement_path, clock=self.fake.clock,
            rss_sampler=self.fake.sample, boot=lambda: "boot-A")

    def test_refreeze_is_pure_preserves_root_ledger_approval_old_records_and_clock(self):
        self.prepare()
        old = {str(p): runner.file_sha(p) for p in self.output.rglob("*") if p.is_file()}
        approval_sha = runner.file_sha(self.approval_path)
        launches = list(self.fake.launches)
        self.fake.now += 10
        child = self.publish()
        self.assertEqual(self.fake.launches, launches)
        self.assertEqual(old, {p: runner.file_sha(p) for p in old})
        self.assertEqual(approval_sha, runner.file_sha(self.approval_path))
        self.assertEqual(child["root_manifest_sha256"], self.manifest_sha)
        self.assertEqual(child["parent_manifest_sha256"], self.manifest_sha)
        self.assertEqual(child["producer_git"], "d" * 40)
        self.assertEqual(runner.verify_manifest(self.output)["generation_index"], 1)
        self.assertEqual(self.ledger()["started_monotonic_s"], 100)
        self.assertEqual(self.ledger()["deadline_monotonic_s"], 14500)

    def test_refreeze_rss_measurement_does_not_modify_parent_ledger_snapshot(self):
        self.prepare()
        before = (self.output / "execution.json").read_bytes()
        self.fake.rss = 100000
        child = self.publish()
        self.assertEqual((self.output / "execution.json").read_bytes(), before)
        self.assertEqual(child["refreeze_peak_process_tree_rss_bytes"], 100000)
        self.assertEqual(Path(child["parent_ledger_path"]).read_bytes(), before)

    def test_explicit_refinement_proves_role_without_rewriting_failed_primary(self):
        self.prepare()
        original = runner.file_sha(self.output / "jobs/A/functional-evidence.json")
        self.publish()
        self.assertTrue(self.run_fake())
        ledger = self.ledger()
        self.assertEqual(set(ledger["attempts"]), {"A", "R1-2ms", "B"})
        self.assertEqual(ledger["manifest_sha256"], self.manifest_sha)
        self.assertEqual(ledger["started_monotonic_s"], 100)
        self.assertEqual(ledger["deadline_monotonic_s"], 14500)
        self.assertEqual(original, runner.file_sha(self.output / "jobs/A/functional-evidence.json"))
        self.assertFalse(self.report(2)["records"][0]["result"]["physical_success"])
        self.assertEqual([name for kind, name in self.fake.launches if kind == "episode"], ["A", "R1-2ms", "B"])
        self.assertTrue((self.output / "generations/0001/jobs/B/worker-result.json").exists())
        view = runner.read_receipt(self.output / "generations/0001/execution.json")
        self.assertTrue(view["snapshot_only"])
        self.assertEqual(view["root_manifest_sha256"], self.manifest_sha)
        self.assertEqual(view["deadline_monotonic_s"], ledger["deadline_monotonic_s"])

    def test_old_controller_success_cannot_release_new_controller_child(self):
        self.prepare(negative=False)
        self.publish()
        before = len([k for k in self.fake.launches if k[0] == "episode"])
        self.assertTrue(self.run_fake(["B"]))
        self.assertEqual(len([k for k in self.fake.launches if k[0] == "episode"]), before)
        self.assertEqual(self.report(2)["records"][1]["state"], "BLOCKED_DEPENDENCY")
        self.assertTrue(self.report(2)["records"][0]["result"]["physical_success"])

    def test_harness_only_generation_reuses_same_src_qualified_role(self):
        self.prepare(negative=False)
        root_source = self.manifest["controller_source_sha256"]
        (self.root / "tests/test_functional_climbing_runner.py").write_text("# committed harness repair\n")
        child = self.publish(self.child_config(refinement=False), controller=False)
        self.assertEqual(child["controller_source_sha256"], root_source)
        self.assertTrue(self.run_fake(["B"]))
        self.assertEqual(set(self.ledger()["attempts"]), {"A", "B"})

    def test_root_approval_must_explicitly_authorize_controller_revisions(self):
        self.prepare(revisions=False)
        with self.assertRaisesRegex(ValueError, "does not authorize"):
            self.publish()
        self.assertFalse((self.output / "generations").exists())

    def test_dirty_uncommitted_producer_cannot_refreeze(self):
        self.prepare(); self.clean = False
        before = runner.file_sha(self.output / "execution.json")
        with self.assertRaisesRegex(ValueError, "committed clean"):
            self.publish()
        self.assertEqual(before, runner.file_sha(self.output / "execution.json"))

    def test_protected_physical_core_and_dependencies_cannot_change(self):
        self.prepare()
        for name in ("schema", "mjcf_builder", "runtime", "grasp", "fatigue", "support", "static_state", "single_hand"):
            path = self.root / "src/boulder_v1" / f"{name}.py"
            before = path.read_bytes(); path.write_bytes(before + b"# not allowed\n")
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "Protected physical core"):
                self.publish()
            path.write_bytes(before)
        path = self.root / "requirements.txt"; before = path.read_bytes(); path.write_bytes(before + b"changed")
        with self.assertRaisesRegex(ValueError, "Protected physical core"):
            self.publish()
        path.write_bytes(before)

    def test_refinement_family_and_spent_id_changes_are_rejected(self):
        self.prepare()
        for field, change in (("fixture", "bench_rf"), ("timestep", .001), ("profile", {**job()["profile"], "grip_capacity": 900}),
                ("goal_contacts", {**job()["goal_contacts"], "RIGHT_HAND": "foreign"}), ("min_pelvis_rise_m", .01),
                ("preparation_s", 5.)):
            raw = self.child_config(); raw["jobs"][-1][field] = change
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.publish(raw)
        raw = self.child_config(); raw["jobs"][0]["foot_path"]["lift_s"] = 9.
        with self.assertRaisesRegex(ValueError, "Spent jobs cannot change"):
            self.publish(raw)
        raw = self.child_config(); raw["jobs"][1]["preparation_s"] = 5.
        with self.assertRaisesRegex(ValueError, "fresh inherited jobs may change only foot_path"):
            self.publish(raw)
        raw = self.child_config(); raw["jobs"][-1]["id"] = "unprovisioned"
        with self.assertRaisesRegex(ValueError, "fresh provisioned"):
            self.publish(raw)

    def test_seed_scene_profile_model_binding_changes_block_before_dispatch(self):
        self.prepare(); child = self.publish()
        refined = child["config"]["jobs"][-1]
        pref = dict(complete=True, native_dispatch_ready=True, request_sha256=runner.value_sha(refined),
            controller_source_sha256=child["controller_source_sha256"],
            fixture_inputs=fixture_inputs(refined), model_xml_sha256=XML_SHA, model_binary_sha256="b" * 64)
        for field, changed in (("seed_qpos", [1., 0., 1., 1., 0., 0., 0.]), ("scene", {"foreign": True}),
                ("profile", {"name": "foreign"}), ("model_binary_sha256", "e" * 64)):
            receipt = copy.deepcopy(pref); receipt["fixture_inputs"][field] = changed
            if field == "model_binary_sha256":
                receipt[field] = changed
            with self.subTest(field=field), self.assertRaises(ValueError):
                runner.bind_preflight(self.output, child, refined, None, receipt)
        self.assertEqual(set(self.ledger()["attempts"]), {"A"})

    def test_missing_root_producer_binding_cannot_be_invented_after_code_change(self):
        self.prepare()
        (self.output / "physical-bindings/B.json").unlink()
        with self.assertRaises(FileNotFoundError):
            self.publish()
        self.assertEqual(set(self.ledger()["attempts"]), {"A"})

    def test_parent_sha_and_old_artifact_corruption_invalidate_child(self):
        self.prepare(); self.publish()
        path = runner.manifest_path(self.output)
        child = runner.read_receipt(path)
        original = path.read_bytes()
        seal_path = path.parent / "refreeze-seal.json"
        original_seal = seal_path.read_bytes()
        child["parent_manifest_sha256"] = "f" * 64
        runner.write_json(path, child, exclusive=False)
        seal = runner.read_receipt(seal_path)
        seal["manifest_sha256"] = runner.file_sha(path)
        runner.write_json(seal_path, seal, exclusive=False)
        with self.assertRaisesRegex(ValueError, "ancestry hash"):
            runner.verify_manifest(self.output)
        path.write_bytes(original)
        seal_path.write_bytes(original_seal)
        with (self.output / "jobs/A/model.xml").open("ab") as stream:
            stream.write(b"tampered")
        with self.assertRaisesRegex(ValueError, "ancestral receipt changed"):
            runner.verify_manifest(self.output)

    def test_refinement_allowance_cannot_be_expanded_by_config(self):
        self.prepare()
        # Test the pure approval boundary independently of an already-bound ledger.
        child = self.publish()
        approval = {**self.approval, "max_refinement_attempts": 0}
        with self.assertRaises(ValueError):
            runner.validate_authorization(approval, child, runner.file_sha(runner.manifest_path(self.output)))
        raw = self.child_config(); raw["provisioned_refinement_slots"].append("extra")
        with self.assertRaisesRegex(ValueError, "replenished"):
            self.publish(raw)

    def test_unrefundable_crash_reservation_blocks_refreeze_without_state_adoption(self):
        self.prepare()
        ledger = self.ledger()
        ledger["state"] = "running"
        ledger["attempts"]["A"].update(state="dispatched", wall_reserved_s=1500)
        runner.write_json(self.output / "execution.json", ledger, exclusive=False)
        before = runner.file_sha(self.output / "execution.json")
        with self.assertRaisesRegex(ValueError, "inactive sealed"):
            self.publish()
        self.assertEqual(before, runner.file_sha(self.output / "execution.json"))
        self.assertEqual(self.ledger()["attempts"]["A"]["wall_reserved_s"], 1500)
        self.assertEqual(set(self.ledger()["attempts"]), {"A"})

    def test_boot_deadline_and_active_lock_restrictions_survive_refreeze(self):
        self.prepare()
        lock = self.output / "execution.lock"; lock.touch()
        with self.assertRaises(FileExistsError):
            self.publish()
        self.assertTrue(lock.exists()); lock.unlink()
        self.fake.now = 14500
        with self.assertRaises(runner.BudgetExceeded):
            self.publish()
        self.assertEqual(self.ledger()["deadline_monotonic_s"], 14500)

    def test_generation_aware_audit_uses_raw_witness_not_failed_primary_flag(self):
        self.prepare(); child = self.publish()
        self.assertTrue(self.run_fake())
        helper = SimpleNamespace(_audit_trajectory=lambda *args: None,
            qualify_episode=lambda record: dict(complete=True, success=record["qualification_passed"]))
        audit = runner.generation_audit(self.output, child, helper)
        self.assertTrue(audit["ok"])
        self.assertFalse(next(r for r in audit["records"] if r["id"] == "A")["success"])
        self.assertEqual(audit["qualified_roles"]["A"], "R1-2ms")
        self.assertEqual(audit["qualified_roles"]["B"], "B")

    def test_generation_worker_uses_bound_snapshot_and_explicit_role_control_view(self):
        self.prepare(); child = self.publish()
        original_budget = runner.CampaignBudget
        seen = []
        helper = SimpleNamespace(__file__=str(self.root / "scripts/functional_climbing_support.py"),
            _audit_trajectory=lambda *args: None,
            qualify_episode=lambda record: dict(complete=True, success=record["qualification_passed"]),
            audit_campaign=lambda directory: self.fail("Must use generation-aware role gate"))
        def episode(declared, output, manifest, budget=None):
            self.assertEqual(runner.read_receipt(output.parent.parent / "manifest.json"), manifest)
            view = runner.read_receipt(output.parent.parent / "execution.json")
            self.assertTrue(view["snapshot_only"])
            self.assertEqual(view["deadline_monotonic_s"], 14500)
            proof = helper.audit_campaign(output.parent.parent)
            self.assertFalse(next(r for r in proof["raw_records"] if r["id"] == "A")["success"])
            if declared["id"] == "B":
                witness = next(r for r in proof["records"] if r["id"] == "A")
                self.assertEqual(witness["witness_id"], "R1-2ms")
                self.assertEqual(witness["kind"], "qualified_role")
            seen.append(declared["id"])
            return self.evidence("episode", declared["id"], output / "worker-request.json", dict(
                complete=True, physical_success=True, qualification_passed=True, job=declared,
                controller_source_sha256=manifest["controller_source_sha256"],
                fixture_inputs=fixture_inputs(declared), native_steps=0))
        helper.run_episode = episode
        def finish(kind, name, path, record):
            if kind != "episode":
                return record
            with patch.object(runner, "boot_id", return_value="boot-A"), \
                    patch.object(runner.time, "monotonic", side_effect=self.fake.clock), \
                    patch.object(runner, "WorkerCampaignBudget", side_effect=lambda ledger, limits, **kw:
                        original_budget(ledger, limits, clock=self.fake.clock, rss_sampler=self.fake.sample)), \
                    patch.object(runner, "install_worker_fences", return_value=SimpleNamespace(violations=[])), \
                    patch.object(runner.importlib, "import_module", return_value=helper):
                self.assertEqual(runner.run_worker("episode", path), 0)
            return None
        self.fake.on_finish = finish
        self.assertTrue(self.run_fake())
        self.assertEqual(seen, ["R1-2ms", "B"])
        self.assertEqual(self.ledger()["attempts"]["B"]["dependency_witnesses"], {"A": "R1-2ms"})

    def test_old_generation_worker_is_rejected_before_helper_import(self):
        self.prepare()
        old_request = Path(self.ledger()["attempts"]["A"]["preflight_path"]).parent / "worker-request.json"
        self.publish()
        with patch.object(runner, "install_worker_fences", side_effect=AssertionError("No stale worker helper")), \
                self.assertRaisesRegex(ValueError, "manifest binding"):
            runner.run_worker("preflight", old_request)

    def test_ancestral_spent_ids_cannot_be_removed_retagged_or_refunded(self):
        self.prepare(); child = self.publish()
        original = self.ledger()
        for mutation in ("remove", "retag", "refund"):
            ledger = copy.deepcopy(original)
            if mutation == "remove":
                del ledger["attempts"]["A"]
            elif mutation == "retag":
                ledger["attempts"]["A"]["controller_source_sha256"] = child["controller_source_sha256"]
            else:
                ledger["attempts"]["A"]["wall_charged_s"] = 0.
            # Ensure the refund is observably different even in a zero-time fake.
            if mutation == "refund" and original["attempts"]["A"]["wall_charged_s"] == 0:
                ledger["attempts"]["A"]["wall_charged_s"] = 1.
            with self.subTest(mutation=mutation), self.assertRaisesRegex(ValueError, "ancestral spent"):
                runner.validate_ledger(ledger, child, self.manifest_sha, runner.file_sha(self.approval_path), "boot-A", self.fake.clock())

    def test_independent_audit_rejects_foreign_epoch_dependency_witness(self):
        self.prepare(); child = self.publish()
        self.assertTrue(self.run_fake())
        ledger = self.ledger()
        ledger["attempts"]["B"]["dependency_witnesses"] = {"A": "A"}
        runner.write_json(self.output / "execution.json", ledger, exclusive=False)
        path = Path(ledger["attempts"]["B"]["directory"]) / "dispatch.json"
        dispatch = runner.read_receipt(path)
        dispatch["dependency_witnesses"] = {"A": "A"}
        runner.write_json(path, dispatch, exclusive=False)
        helper = SimpleNamespace(_audit_trajectory=lambda *args: None,
            qualify_episode=lambda record: dict(complete=True, success=record["qualification_passed"]))
        with self.assertRaisesRegex(ValueError, "controller epoch"):
            runner.generation_audit(self.output, child, helper)

    def test_refreeze_cli_is_plan_only_and_uses_original_approval(self):
        self.prepare()
        refinement = self.root / "configs/refinement.json"
        refinement.write_text(json.dumps(self.child_config()))
        (self.root / "src/boulder_v1/foot_planning.py").write_text("# committed fix\n")
        self.commit = "d" * 40
        before = (self.output / "execution.json").read_bytes()
        actual = runner.refreeze_campaign
        def refreeze(directory, config_path, approval_path, **repair):
            return actual(directory, config_path, approval_path, clock=self.fake.clock,
                          rss_sampler=self.fake.sample, boot=lambda: "boot-A", **repair)
        with patch.object(runner, "refreeze_campaign", side_effect=refreeze), \
                patch.object(runner.importlib, "import_module", side_effect=AssertionError("No refreeze helper imports")), \
                patch.object(sys, "stdout", io.StringIO()) as stdout:
            self.assertEqual(runner.main(["--refreeze", "--output", str(self.output), "--refinement-config", str(refinement)]), 0)
        self.assertEqual(json.loads(stdout.getvalue())["generation_index"], 1)
        self.assertEqual((self.output / "execution.json").read_bytes(), before)

    def test_default_refreeze_sampler_does_not_import_psutil_or_native_packages(self):
        self.prepare()
        refinement = self.root / "configs/refinement.json"
        refinement.write_text(json.dumps(self.child_config()))
        self.commit = "d" * 40
        with patch.object(runner, "proc_tree_rss", return_value=1024) as sampler:
            result = runner.refreeze_campaign(self.output, refinement, clock=self.fake.clock, boot=lambda: "boot-A")
        self.assertEqual(result["generation_index"], 1)
        self.assertGreater(sampler.call_count, 0)

    def test_refreeze_publication_overrun_cannot_leave_dispatchable_generation(self):
        self.prepare()
        old_ledger = (self.output / "execution.json").read_bytes()
        original = runner.write_json
        def slow(path, value, **kwargs):
            original(path, value, **kwargs)
            if Path(path).name == "refreeze-seal.json":
                self.fake.now += 14400
        with patch.object(runner, "write_json", side_effect=slow), self.assertRaises(runner.BudgetExceeded):
            self.publish()
        self.assertEqual((self.output / "execution.json").read_bytes(), old_ledger)
        self.assertTrue((self.output / "generations/0001/refreeze-failed.json").exists())
        with self.assertRaisesRegex(ValueError, "refreeze failed"):
            runner.verify_manifest(self.output)

    def test_unsealed_generation_is_never_accepted(self):
        self.prepare(); self.publish()
        (self.output / "generations/0001/refreeze-seal.json").unlink()
        with self.assertRaises(FileNotFoundError):
            runner.verify_manifest(self.output)

    def test_root_manifest_cannot_be_relocated_to_clone_campaign_budget(self):
        self.prepare()
        cloned = self.root / "outputs/cloned"
        cloned.mkdir()
        runner.write_json(cloned / "manifest.json", runner.read_receipt(self.output / "manifest.json"))
        with self.assertRaisesRegex(ValueError, "cloned or relocated"):
            runner.generation_chain(cloned)

    def test_new_preflight_foreign_scene_stops_before_paid_refinement_dispatch(self):
        self.prepare(); self.publish()
        def finish(kind, name, path, record):
            if kind == "preflight" and name == "R1-2ms":
                record["fixture_inputs"]["scene"] = {"changed_geometry": True}
            return self.evidence(kind, name, path, record)
        self.fake.on_finish = finish
        self.assertFalse(self.run_fake())
        self.assertEqual(set(self.ledger()["attempts"]), {"A"})
        self.assertIn("root model/seed/profile/scene/gains/goal", self.report(2)["errors"][0])

    def test_committed_check_calls_only_git_and_rejects_dirty_status(self):
        # Exercise the implementation, not its injection, without a real commit.
        with patch.object(runner.subprocess, "run", return_value=SimpleNamespace(stdout=" M src/changed.py\n")) as command:
            with self.assertRaisesRegex(ValueError, "committed clean"):
                self.real_committed()
            self.assertEqual(command.call_count, 1)
        with patch.object(runner.subprocess, "run", return_value=SimpleNamespace(stdout="")) as command:
            self.assertEqual(self.real_committed(), self.commit)
            self.assertEqual([call.args[0][1] for call in command.call_args_list], ["status", "ls-files"])


class RenderTests(Workspace):
    def test_prerequisite_chain_success_never_becomes_a_climbing_demonstration(self):
        prerequisite = job("contact-prerequisite", fixture="short")
        prerequisite.update(qualification_scope="prerequisite",
            moves=[["RIGHT_HAND", "reach_target"], ["LEFT_FOOT", "foot_target"]])
        prerequisite["goal_contacts"]["RIGHT_HAND"] = "reach_target"
        self.freeze([prerequisite]); self.approve()
        self.assertTrue(self.run_fake())
        report = self.report()
        self.assertTrue(report["records"][0]["result"]["qualification_passed"])
        self.assertIsNotNone(report["render"]["selection"]["qualified_connected"])
        self.assertFalse(report["functional_demo_qualified"])
        self.assertIn("prerequisite", report["functional_demo_scope"])
        runner.verify_seal(self.output, self.ledger())

    def setup_campaign(self):
        connected = job("connected", fixture="short")
        connected["moves"] = [["LEFT_HAND", "left_reach_target"], ["RIGHT_HAND", "reach_target"], ["LEFT_FOOT", "foot_target"]]
        connected["goal_contacts"].update(LEFT_HAND="left_reach_target", RIGHT_HAND="reach_target")
        self.freeze([connected, job("failure"), job("other-failure")]); self.approve()
        self.fake.negative.update(("failure", "other-failure"))
        for key in ("failure", "other-failure"):
            self.fake.records[("episode", key)] = dict(native_steps=1000)

    def test_render_is_separate_budgeted_stage_with_two_representative_jobs(self):
        self.setup_campaign()
        self.assertTrue(self.run_fake())
        report = self.report()
        rendered = report["render"]
        self.assertEqual(rendered["selection"], dict(qualified_connected="connected", failure="failure"))
        self.assertEqual(set(rendered["videos"]), {"connected", "failure"})
        self.assertTrue(report["functional_demo_qualified"])
        kinds = [kind for kind, _ in self.fake.launches]
        self.assertLess(kinds.index("render"), kinds.index("audit"))
        runner.verify_seal(self.output, self.ledger())
        seal = runner.read_receipt(self.output / "seals/0001.json")
        self.assertEqual(seal["render_sha256"], runner.file_sha(self.output / "renders/0001/worker-result.json"))

    def test_render_failure_preserves_physical_goal_but_not_demo_verdict(self):
        self.setup_campaign()
        self.fake.records[("render", None)] = dict(complete=False)
        self.assertFalse(self.run_fake())
        report = self.report()
        self.assertTrue(report["records"][0]["result"]["physical_success"])
        self.assertTrue(report["records"][0]["result"]["qualification_passed"])
        self.assertFalse(report["functional_demo_qualified"])
        self.assertEqual(report["publication_failure_class"], "EVIDENCE_PUBLICATION_FAILURE")
        self.assertFalse((self.output / "seals/0001.json").exists())
        self.assertNotIn(("audit", None), self.fake.launches)

    def test_render_phase_timeout_uses_original_budget_without_new_time(self):
        self.setup_campaign()
        def slow(kind, name, path, record):
            if kind == "render":
                self.fake.now += runner.RENDER_TIMEOUT_S + 1
            return record
        self.fake.on_finish = slow
        self.assertFalse(self.run_fake())
        self.assertIn("RENDER_TIMEOUT", self.report()["errors"][0])
        self.assertEqual(self.ledger()["deadline_monotonic_s"], 14500)
        self.assertEqual(self.ledger()["publication_reserved_s"], 900)
        self.assertTrue(all(p.cleaned for p in self.fake.processes))

    def test_helper_generic_budget_callback_honors_publication_mode(self):
        ledger = dict(started_monotonic_s=0., deadline_monotonic_s=14400., attempts={})
        self.fake.now = 13510.  # Past execution cutoff, still inside reserved publication.
        budget = runner.CampaignBudget(ledger, dict(runner.LIMIT_CEILINGS), clock=self.fake.clock, rss_sampler=self.fake.sample)
        budget.publishing = True
        budget.publication_deadline = 13700.
        budget.check("helper fallback callback")
        strict = runner.CampaignBudget(ledger, dict(runner.LIMIT_CEILINGS), clock=self.fake.clock, rss_sampler=self.fake.sample)
        with self.assertRaisesRegex(runner.BudgetExceeded, "CUMULATIVE_WALL_LIMIT"):
            strict.check(publication=False)

    def test_render_receipt_io_crossing_publication_reserve_cannot_seal(self):
        self.setup_campaign()
        original = runner.write_json
        def slow(path, value, **kwargs):
            original(path, value, **kwargs)
            if Path(path).name == "worker-result.json" and Path(path).parent.parent.name == "renders":
                self.fake.now += 901
        with patch.object(runner, "write_json", side_effect=slow):
            self.assertFalse(self.run_fake())
        self.assertFalse(self.report()["functional_demo_qualified"])
        self.assertIn("CUMULATIVE_WALL_LIMIT", self.report()["errors"][0])
        self.assertNotIn(("audit", None), self.fake.launches)
        self.assertEqual(self.ledger()["started_monotonic_s"], 100)

    def test_render_report_cannot_substitute_foreign_source_recording(self):
        self.setup_campaign()
        def corrupt(kind, name, path, result):
            if kind == "render":
                video = result["videos"]["connected"][0]
                report_path = str(Path(video).with_suffix(".json"))
                report = runner.read_receipt(self.output / report_path)
                report["input_identity"]["trajectory_sha256"] = "f" * 64
                runner.write_json(self.output / report_path, report, exclusive=False)
                result["artifacts_sha256"][report_path] = runner.file_sha(self.output / report_path)
            return result
        self.fake.on_finish = corrupt
        self.assertFalse(self.run_fake())
        self.assertIn("source/timing/no-physics", self.report()["errors"][0])

    def test_unlisted_extra_render_cannot_escape_view_and_artifact_cap(self):
        self.setup_campaign()
        def extra(kind, name, path, result):
            if kind == "render":
                (path.parent / "artifacts/undeclared.mp4").write_bytes(b"not indexed")
            return result
        self.fake.on_finish = extra
        self.assertFalse(self.run_fake())
        self.assertIn("Unlisted/missing render artifacts", self.report()["errors"][0])

    def test_bench_only_or_zero_interval_rejection_is_not_a_functional_demo(self):
        self.freeze(); self.approve()
        self.assertTrue(self.run_fake())
        self.assertEqual(self.report()["render"]["selection"], dict(qualified_connected=None, failure=None))
        self.assertFalse(self.report()["functional_demo_qualified"])
        records = {"LF": dict(complete=True, physical_success=False, qualification_passed=False, native_steps=0)}
        self.assertEqual(runner.render_selection(records, self.ledger(), self.manifest), dict(qualified_connected=None, failure=None))

    def test_video_artifact_corruption_invalidates_campaign_seal(self):
        self.setup_campaign(); self.assertTrue(self.run_fake())
        relative = self.report()["render"]["videos"]["connected"][0]
        with (self.output / relative).open("ab") as stream:
            stream.write(b"corrupt")
        with self.assertRaisesRegex(ValueError, "checksum"):
            runner.verify_seal(self.output, self.ledger())

    def test_explicit_helper_metadata_seal_is_hash_bound_without_self_hash_cycle(self):
        self.setup_campaign()
        def seal(kind, name, path, result):
            if kind == "render":
                output = path.parent / "artifacts/render-seal.json"
                runner.write_json(output, result)
                return {**runner.read_receipt(output), "seal_path": str(output), "seal_sha256": runner.file_sha(output)}
            return result
        self.fake.on_finish = seal
        self.assertTrue(self.run_fake())
        path = Path(self.report()["render"]["seal_path"])
        with path.open("ab") as stream:
            stream.write(b"tampered")
        with self.assertRaisesRegex(ValueError, "metadata seal"):
            runner.verify_seal(self.output, self.ledger())

    def test_representative_selection_matches_highest_move_native_task_not_first_goal(self):
        path = Path(runner.__file__).resolve().parents[1] / "configs/functional_climbing_qualification.json"
        config = runner.read_json(path)
        candidates = {j["id"]: j for j in config["jobs"] if j["id"] in ("C-connected-2ms", "D-connected-2ms", "six-outboard-2ms")}
        manifest = dict(config=config, controller_source_sha256="c" * 64)
        ledger = dict(attempts={key: dict(job=j, controller_source_sha256="c" * 64) for key, j in candidates.items()})
        records = {key: dict(complete=True, physical_success=True, qualification_passed=True, native_steps=1000, moves=j["moves"])
                   for key, j in candidates.items()}
        self.assertEqual(runner.render_selection(records, ledger, manifest)["qualified_connected"], "six-outboard-2ms")
        del records["six-outboard-2ms"]
        self.assertEqual(runner.render_selection(records, ledger, manifest)["qualified_connected"], "C-connected-2ms")

    def test_render_model_kinematics_use_no_step_guards_not_audit_import_ban(self):
        from scripts import run_reliability_tests as fences
        events = []
        state = fences.GuardState()
        with patch.object(fences, "install_guards", side_effect=lambda: events.append("no-step") or state), \
                patch.object(fences, "install_io_fence", side_effect=lambda s: events.append("io")), \
                patch.object(runner, "guard_render_processes", side_effect=lambda *a: events.append("encoders")), \
                patch.object(fences, "guard_child_processes", side_effect=AssertionError("Generic fence blocks legitimate encoders")):
            self.assertIs(runner.install_worker_fences("render", render_tools=self.fake.tools,
                render_output_dir=self.root / "outputs/render"), state)
        self.assertEqual(events, ["no-step", "io", "encoders"])

    def test_render_descendant_rss_counts_against_original_tree_cap(self):
        self.setup_campaign()
        def exceed(kind, name, path):
            if kind == "render":
                self.fake.rss = 4294967297  # Parent + renderer + encoder, not worker-only RSS.
        self.fake.on_launch = exceed
        self.assertFalse(self.run_fake())
        self.assertIn("PROCESS_TREE_RSS_LIMIT", self.report()["errors"][0])
        self.assertEqual(self.ledger()["peak_process_tree_rss_bytes"], 4294967297)
        self.assertFalse(self.report()["functional_demo_qualified"])
        self.assertTrue(all(p.cleaned for p in self.fake.processes))

    def test_tree_sampler_includes_encoder_descendants_without_real_psutil(self):
        class MissingProcess(Exception):
            pass
        encoder = SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=30))
        worker = SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=20))
        def children(*, recursive):
            self.assertTrue(recursive); return [worker, encoder]
        owner = SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=10), children=children)
        with patch.dict(sys.modules, {"psutil": SimpleNamespace(Process=lambda: owner, NoSuchProcess=MissingProcess)}):
            self.assertEqual(runner.tree_rss(), 60)

    def test_render_worker_audits_saved_source_before_fake_renderer_and_bounds_context(self):
        self.setup_campaign(); self.assertTrue(self.run_fake())
        manifest = runner.verify_manifest(self.output)
        ledger = self.ledger(); ledger["state"] = "running"
        runner.write_ledger(self.output, ledger, manifest)
        request = runner.worker_request(self.output / "renders/manual", "render", self.manifest_sha,
            approval_path=self.approval_path, approval_sha=runner.file_sha(self.approval_path),
            render_selection=self.report()["render"]["selection"], render_tools=self.fake.tools)
        helper = SimpleNamespace(__file__=str(self.root / "scripts/functional_climbing_support.py"),
            _audit_trajectory=lambda *a: None,
            qualify_episode=lambda record: dict(complete=True, success=record["qualification_passed"]))
        events = []
        def render(directory, *, budget):
            events.append("helper")
            self.assertEqual(budget.ledger["deadline_monotonic_s"], 14500)
            self.assertEqual(budget.publication_deadline, ledger["publication_deadline_monotonic_s"])
            self.assertEqual(budget.render_selection, self.report()["render"]["selection"])
            self.assertEqual(budget.render_max_angles, 2)
            return self.fake.render(request, runner.read_receipt(request))
        helper.render_campaign = render
        def fences(kind, **kwargs):
            self.assertEqual(kind, "render")
            self.assertEqual(kwargs["render_tools"], self.fake.tools)
            events.append("guards")
            return SimpleNamespace(violations=[])
        original = runner.CampaignBudget
        with patch.object(runner, "boot_id", return_value="boot-A"), \
                patch.object(runner.time, "monotonic", side_effect=self.fake.clock), \
                patch.object(runner, "WorkerCampaignBudget", side_effect=lambda state, limits, **kw:
                    original(state, limits, clock=self.fake.clock, rss_sampler=self.fake.sample)), \
                patch.object(runner, "install_worker_fences", side_effect=fences), \
                patch.object(runner.importlib, "import_module", return_value=helper), \
                patch.object(runner, "discover_render_tools", return_value=self.fake.tools), patch.dict(os.environ):
            self.assertEqual(runner.run_worker("render", request), 0)
        self.assertEqual(events, ["guards", "helper"])
        self.assertTrue(runner.load_worker_result(request)["complete"])

    def test_seed_and_task_normalization_are_not_replaced_by_model_hashes(self):
        declared = job()
        preflight = dict(fixture_inputs=fixture_inputs(declared), model_xml_sha256=XML_SHA, model_binary_sha256="b" * 64,
                         controller_source_sha256="c" * 64)
        for field, value in (("seed_qpos", [1., 0., 1., 1., 0., 0., 0.]), ("scene", {"foreign": True}),
                ("profile", {"name": "foreign"}), ("task", {"left_quality": .3, "right_quality": 1.}), ("dt_s", .001)):
            inputs = fixture_inputs(declared)
            inputs[field] = value
            record = dict(complete=True, physical_success=True, qualification_passed=True, job=declared,
                          fixture_inputs=inputs, controller_source_sha256="c" * 64)
            with self.subTest(field=field), self.assertRaises(ValueError):
                runner.episode_complete(record, job=declared, preflight=preflight)

    def test_encoder_fence_allows_only_bound_local_pipe_encoding_and_probe(self):
        output = self.root / "outputs/render"
        output.mkdir()
        video = str(output / "demo.mp4")
        encoder = self.fake.tools["ffmpeg"]["path"]
        probe = self.fake.tools["ffprobe"]["path"]
        command = [encoder, "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-s", "1280x720", "-pix_fmt", "rgb24",
            "-r", "30", "-i", "-", "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-threads", "2", video]
        runner.validate_render_command(command, self.fake.tools, output)
        runner.validate_render_command([probe, "-v", "error", "-count_frames", "-select_streams", "v:0",
            "-show_entries", "stream=nb_read_frames,duration", "-of", "json", video], self.fake.tools, output)
        runner.validate_render_command([encoder, "-version"], self.fake.tools, output)
        runner.validate_render_command([encoder, "-hide_banner", "-encoders"], self.fake.tools, output)
        for bad in ([sys.executable, "-c", "raise SystemExit(0)"], [encoder, "-i", "https://example.test/video", video],
                [encoder, "-f", "lavfi", "-i", "movie=foreign", video], command[:-1] + [str(self.root / "foreign.mp4")],
                command[:-1] + ["-vf", "movie=foreign", video], "ffmpeg shell command"):
            with self.subTest(command=bad), self.assertRaises(ValueError):
                runner.validate_render_command(bad, self.fake.tools, output)

    def test_encoder_children_remain_in_supervised_process_group_and_violations_stick(self):
        from scripts import run_reliability_tests as fences
        output = self.root / "outputs/render"; output.mkdir()
        command = [self.fake.tools["ffmpeg"]["path"], "-version"]
        state, hooks, calls = fences.GuardState(), [], []
        def fake_popen(command, *args, **kwargs):
            calls.append(kwargs); return SimpleNamespace()
        with patch.object(sys, "addaudithook", side_effect=hooks.append), patch.object(subprocess, "Popen", new=fake_popen):
            runner.guard_render_processes(state, self.fake.tools, output)
            subprocess.Popen(command, preexec_fn=os.setpgrp, start_new_session=True, close_fds=False)
            self.assertIsNone(calls[0]["preexec_fn"])
            self.assertFalse(calls[0]["start_new_session"])
            self.assertTrue(calls[0]["close_fds"])
            with self.assertRaises(fences.NonphysicalViolation):
                subprocess.Popen(command, shell=True)
            with self.assertRaises(fences.NonphysicalViolation):
                hooks[0]("subprocess.Popen", (sys.executable, [sys.executable, "-c", "pass"], None, None))
        self.assertEqual(len(state.violations), 2)


if __name__ == "__main__":
    unittest.main()
