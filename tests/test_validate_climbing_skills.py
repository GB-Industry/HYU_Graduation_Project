"""Synthetic orchestration/state contracts only; no native physics or training."""
from contextlib import contextmanager
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from boulder_v1 import climbing_skills
from boulder_v1.fatigue import HandFatigueState, advance_stamina
from boulder_v1.rl_fixture import TaskConfig
from boulder_v1.schema import Affordance, Limb, SourceType
from scripts import evaluation_support, ppo_pilot_support, render_skill_sequence
from scripts import validate_climbing_skills as runner


MOVES = [["RIGHT_HAND", "reach_target"], ["LEFT_FOOT", "foot_target"],
         ["LEFT_HAND", "left_reach_target"], ["RIGHT_FOOT", "right_foot_target"],
         ["RIGHT_HAND", "reach_target_2"], ["LEFT_FOOT", "foot_target_2"],
         ["LEFT_HAND", "left_reach_target_2"], ["RIGHT_FOOT", "right_foot_target_2"]]


def job(name="eight", count=8, record=False, dt=.002):
    moves = MOVES[:count]
    return {"id": name, "fixture": "two_level", "foot_reference_mode": "bounded", "timestep": dt,
            "profile": {"name": "synthetic"}, "moves": moves, "goal_contacts": dict(moves),
            "min_pelvis_rise_m": .12 if count > 3 else .07, "record": record, "group": "diagnostic"}


def integration(model, data):
    return np.concatenate(([data.time], data.qpos, data.qvel, data.ctrl, data.eq_active, data.qacc_warmstart))


class FakeManager:
    def __init__(self, session):
        self.model, self.data, self.scene, self.profile = session.model, session.data, session.scene, session.profile
        self.fatigue_enabled = True
        self.states = {l: HandFatigueState() for l in Limb if l.is_hand}

    def is_attached(self, limb):
        return bool(self.data.eq_active[0 if limb == Limb.LEFT_HAND else 1])

    def _reaction(self, limb, data):
        return (0., 0., 20.)

    def fatigue_snapshot(self):
        return dict(self.states)

    def completed_native_step(self, before, *, applied_data=None):
        dt = self.model.opt.timestep
        self.states = {l: replace(s, stamina=advance_stamina(s.stamina, attached=self.is_attached(l),
            load=20. if self.is_attached(l) else 0., base_capacity=850.,
            fatigue_rate=self.profile.grip_fatigue_rate, recovery_rate=self.profile.grip_recovery_rate, dt=dt),
            attached=self.is_attached(l), base_capacity=850., load=20. if self.is_attached(l) else 0.,
            step_count=s.step_count + 1, time=self.data.time, interval_start_time=before, dt=dt,
            force_epoch="applied_preintegration_solve" if self.is_attached(l) else "detached_recovery")
            for l, s in self.states.items()}


@dataclass
class FakeSelection:
    selected_name: str = "stock_lateral_no_rise"
    preparation_qpos: tuple = tuple((float(i),) * 32 for i in range(81))


@dataclass(frozen=True)
class FakeReference:
    number: int


class FakeSession:
    fail_at = None
    atomic = bad_reference = bad_query = bad_fatigue = False
    stale_readiness = invalid_contacts = source_failure = False
    extra_step = False
    instances = []

    def __init__(self, profile, timestep, *, fixture, foot_reference_mode, **kwargs):
        self.profile, self.timestep = profile, timestep
        self.kwargs = kwargs
        self.model = SimpleNamespace(opt=SimpleNamespace(timestep=timestep), nq=32, nv=31, nu=25, neq=2,
            njnt=26, jnt_type=np.array([0] + [3] * 25), jnt_qposadr=np.array([0, *range(7, 32)]))
        self.data = SimpleNamespace(time=0., qpos=np.zeros(32), qvel=np.zeros(31), ctrl=np.zeros(25),
            eq_active=np.ones(2, dtype=bool), qacc_warmstart=np.zeros(31), qacc=np.zeros(31),
            qfrc_actuator=np.zeros(31), qfrc_applied=np.zeros(31), xfrc_applied=np.zeros((2, 6)),
            efc_force=np.zeros(2), warning=[])
        self.data.qpos[2:4] = (1., 1.)
        self.scene = SimpleNamespace(to_dict=lambda: {"fixture": fixture},
            region=lambda hold: SimpleNamespace(source_type=SourceType.HOLD, affordances=(Affordance.GRASP, Affordance.STEP)))
        self.fixture_inputs = {"mjcf_xml": "<mujoco/>", "model_xml_sha256": hashlib.sha256(b"<mujoco/>").hexdigest()}
        self.reference = self.manager = self.last_transfer = self.last_selection = None
        self.initialized, self.calls, self.native_count = False, [], 0
        self.contacts = {l: "source_" + l.value for l in Limb}
        self.instances.append(self)

    @property
    def unwrapped(self):
        return self

    def advance(self, count):
        for _ in range(count):
            before = self.data.time
            mujoco.mj_step(self.model, self.data)
            self.manager.completed_native_step(before, applied_data=self.data)

    def initialize(self):
        assert self.manager is None
        self.manager, self.reference, self.initialized = FakeManager(self), FakeReference(0), True
        self.advance(round(2. / self.timestep))
        return {"success": not self.source_failure, "steps": self.native_count,
                "status": "SOURCE_FAILURE" if self.source_failure else "SUCCESS", "duration_s": 2.}

    def measure(self):
        state = tuple(integration(self.model, self.data))
        return {"time_s": self.data.time, "state": state, "integration_state": state,
                "pelvis_world_m": (0., 0., self.data.qpos[2]),
                "climber_com_world_m": (0., 0., self.data.qpos[2] + .2),
                "contacts": dict(self.contacts), "contacts_valid": not (self.invalid_contacts and self.calls)}

    def move(self, limb, target):
        index, incoming, before = len(self.calls), self.reference, self.measure()
        self.calls.append((limb, target))
        failed = index == self.fail_at
        count = 0 if failed and self.atomic else 30
        if count:
            self.data.eq_active[1] = False
            self.advance(5)
            self.data.eq_active[1] = True
            self.advance(count - 5)
        if not failed:
            self.contacts[limb] = target
            self.reference = FakeReference(index + 1)
        after = self.measure()
        self.last_selection = FakeSelection()
        self.last_transfer = {"success": not failed, "status": "CONTACT_LOSS" if failed else "SUCCESS",
            "steps": count, "duration_s": count * self.timestep, "initial_state": before["state"],
            "final_state": after["state"], "initial_integration_state": before["integration_state"],
            "final_integration_state": after["integration_state"],
            "incoming_reference": FakeReference(-1) if self.bad_reference else incoming,
            "final_reference": self.reference if not failed else None,
            "reference_query_audit": {"unchanged": not self.bad_query},
            "readiness": {"ready": not failed, "duration": .5,
                          "time": after["time_s"] - self.timestep if self.stale_readiness else after["time_s"]}}
        if self.extra_step:
            self.advance(1)
        return self.last_transfer


def fake_step(model, data, *args, **kwargs):
    session = next(s for s in reversed(FakeSession.instances) if s.data is data)
    session.native_count += 1
    data.time = session.native_count * model.opt.timestep
    if session.calls:
        data.qpos[2] += -.001 if len(session.calls) - 1 == session.fail_at else .001
    data.qacc_warmstart[6:] += .0001


class FakeMeter:
    def __init__(self, session):
        self.session, self.phase, self.completions = session, None, []
        self.counts = {p: 0 for p in ("source", "actions")}

    @contextmanager
    def observe(self, phase, moving_limb=None):
        self.phase = phase
        count = self.session.native_count
        if phase == "actions":
            assert isinstance(moving_limb, Limb)
        yield
        self.counts[phase] += self.session.native_count - count

    def record_completion(self, info):
        self.completions.append((self.phase, info))

    def summary(self):
        return {"available": True, **{p: {"native_intervals": n, "fatigue_updates": n} for p, n in self.counts.items()}}


class TestWorkspace(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(dir="/tmp/opencode")))
        self.output = self.root / "outputs/study"
        self.output.mkdir(parents=True)
        self.enterContext(patch.object(runner, "ROOT", self.root))
        for name in ("mj_step", "mj_forward"):
            self.enterContext(patch.object(mujoco, name, side_effect=AssertionError("Forbidden native " + name)))
        self.enterContext(patch.object(mujoco.MjModel, "from_xml_string", side_effect=AssertionError("No model compilation")))

    def freeze(self, jobs):
        self.manifest = {"config": {"max_wall_s": 14400, "max_episodes": 20, "workers": 2, "jobs": jobs}}
        runner.write_json(self.output / "manifest.json", self.manifest, exclusive=True)
        self.enterContext(patch.object(runner, "verify_manifest", return_value=self.manifest))

    def native_fakes(self):
        self.enterContext(patch.object(climbing_skills, "NativeClimbingSession", FakeSession))
        self.enterContext(patch.object(evaluation_support, "QualityMeter", FakeMeter))
        self.enterContext(patch.object(ppo_pilot_support, "GraspManager", FakeManager))
        self.enterContext(patch.object(ppo_pilot_support, "_integration_state", integration))
        self.enterContext(patch.object(mujoco, "mj_step", side_effect=fake_step))

    def dispatch(self, declared):
        directory = self.output / "jobs" / declared["id"]
        directory.mkdir(parents=True)
        runner.write_json(directory / "dispatch.json", {"job": declared,
            "manifest_sha256": runner.file_sha(self.output / "manifest.json")})
        runner.write_json(self.output / "execution.json", {"dispatched": {
            declared["id"]: {"state": "dispatched", "job_sha256": runner.value_sha(declared)}}})
        return directory


class RunnerTests(TestWorkspace):
    def test_all_eight_moves_continue_past_first_three_with_one_source(self):
        declared = job()
        self.freeze([declared])
        self.dispatch(declared)
        self.native_fakes()
        result = runner.run_one(declared, self.output)
        self.assertTrue(result["success"], result["error"])
        self.assertEqual((result["completed_moves"], result["source_steps"], result["action_steps"]), (8, 1000, 240))
        self.assertEqual(result["native_steps"], result["fatigue_updates"])
        self.assertAlmostEqual(result["pelvis_rise_m"], .24)
        self.assertAlmostEqual(result["after_three_measurement"]["pelvis_world_m"][2], 1.09)
        self.assertAlmostEqual(result["climber_com_rise_m"], .24)
        self.assertEqual(len(result["candidates"][0]["preparation_qpos"]), 81)
        self.assertTrue(all(all(v for k, v in b.items() if k not in ("time_s", "move_index"))
                            for b in result["sequence_boundaries"]))
        self.assertEqual(result["macro_rows"][-1]["fatigue"]["LEFT_HAND"]["step_count"], 1240)
        self.assertEqual(FakeSession.instances[-1].kwargs, {})
        with self.assertRaises(FileExistsError):
            runner.run_one(declared, self.output)

    def test_task_is_physical_constructor_input_with_actual_profile_and_unchanged_source_counts(self):
        jobs = []
        for capacity, dt in ((850., .002), (425., .001), (382.5, .002)):
            declared = job(f"task-{capacity}", dt=dt)
            declared.update(task={"left_quality": 1, "right_quality": .3},
                            profile={"name": f"capacity-{capacity}", "grip_capacity": capacity})
            jobs.append(declared)
        self.freeze(jobs)
        self.native_fakes()
        for declared in jobs:
            with self.subTest(capacity=declared["profile"]["grip_capacity"]):
                self.dispatch(declared)
                result = runner.run_one(declared, self.output)
                session = FakeSession.instances[-1]
                self.assertEqual(session.kwargs, {"task": TaskConfig(left_quality=1., right_quality=.3)})
                self.assertEqual(session.profile.grip_capacity, declared["profile"]["grip_capacity"])
                self.assertEqual(result["job"], declared)
                self.assertEqual(result["source_steps"], round(2. / declared["timestep"]))
                self.assertEqual(result["quality"]["source"]["native_intervals"], result["source_steps"])
                self.assertEqual(result["completed_moves"], 8)
                self.assertTrue(result["goal_contacts_match"])
                self.assertTrue(result["success"], result["error"])

    def test_invalid_task_is_rejected_before_attempt_or_session_construction(self):
        declared = {**job(), "task": {"left_quality": 1., "right_quality": True}}
        self.freeze([declared])
        directory = self.dispatch(declared)
        with patch.object(climbing_skills, "NativeClimbingSession") as construct:
            with self.assertRaisesRegex(ValueError, "task requires"):
                runner.run_one(declared, self.output)
            construct.assert_not_called()
        self.assertFalse((directory / "attempt.json").exists())

    def test_1ms_source_counts_and_terminal_sparse_contract(self):
        declared = job(record=True, dt=.001)
        self.freeze([declared])
        directory = self.dispatch(declared)
        self.native_fakes()
        with patch.object(FakeSession, "fail_at", 4):
            result = runner.run_one(declared, self.output)
        self.assertTrue(result["complete"])
        self.assertFalse(result["success"])
        self.assertEqual((result["source_steps"], result["completed_moves"], result["failed_index"]), (2000, 4, 4))
        session = FakeSession.instances[-1]
        with patch.object(mujoco.MjModel, "from_xml_string", return_value=session.model), \
                patch.object(mujoco, "mj_forward", side_effect=AssertionError("No display force solve")):
            _, arrays, metadata, _ = render_skill_sequence.load_recording(directory)
        self.assertEqual(arrays["time_s"][0], 2.)
        self.assertEqual(arrays["time_s"][-1], session.data.time)
        np.testing.assert_array_equal(arrays["qpos"][-1], session.data.qpos)
        self.assertAlmostEqual(arrays["qpos"][-1, 2], 1.09)
        self.assertLessEqual(np.diff(arrays["time_s"]).max(), .05 + 1e-10)
        self.assertFalse(metadata["full_dynamics_checkpoint"])
        self.assertEqual([b["move_index"] for b in metadata["move_boundaries"]], list(range(5)))
        self.assertEqual(metadata["phase"], "native interval")
        self.assertIn(False, arrays["eq_active"][:, 1])
        for boundary in metadata["move_boundaries"]:
            index = np.flatnonzero((arrays["time_s"] == boundary["time_s"]) &
                                   (arrays["move_index"] == boundary["move_index"]))[0]
            if index:
                self.assertLessEqual(arrays["time_s"][index] - arrays["time_s"][index - 1], .001 + 1e-10)
        runner.load_result(declared, self.output, runner.file_sha(self.output / "manifest.json"))
        with (directory / "trajectory.npz").open("ab") as stream:
            stream.write(b"tampered")
        with self.assertRaisesRegex(ValueError, "SHA"):
            runner.load_result(declared, self.output, runner.file_sha(self.output / "manifest.json"))

    def test_atomic_rejection_is_terminal_without_extra_steps(self):
        declared = job(record=True)
        self.freeze([declared])
        directory = self.dispatch(declared)
        self.native_fakes()
        with patch.object(FakeSession, "fail_at", 1), patch.object(FakeSession, "atomic", True):
            result = runner.run_one(declared, self.output)
        self.assertEqual((result["action_steps"], result["completed_moves"], result["failed_index"]), (30, 1, 1))
        self.assertEqual(len(FakeSession.instances[-1].calls), 2)
        with patch.object(mujoco.MjModel, "from_xml_string", return_value=FakeSession.instances[-1].model):
            render_skill_sequence.load_recording(directory)

    def test_goal_contacts_rise_current_readiness_and_support_are_all_required(self):
        for condition in ("goal", "rise", "stale_readiness", "invalid_contacts"):
            with self.subTest(condition=condition):
                declared = job(condition)
                if condition == "goal":
                    declared["goal_contacts"] = {"LEFT_HAND": "not_attained"}
                if condition == "rise":
                    declared["min_pelvis_rise_m"] = 1.
                self.freeze([declared])
                self.dispatch(declared)
                self.native_fakes()
                with patch.object(FakeSession, condition, True) if condition not in ("goal", "rise") else patch.object(FakeSession, "atomic", False):
                    result = runner.run_one(declared, self.output)
                self.assertFalse(result["success"])
                self.assertEqual(result["status"], "GOAL_NOT_REACHED")
                # Independent synthetic study for each case, not a physics reset.
                self.output = self.root / "outputs" / (condition + "-next")
                self.output.mkdir()

    def test_boundary_or_query_corruption_fails_closed_at_first_move(self):
        for condition in ("bad_reference", "bad_query", "extra_step"):
            with self.subTest(condition=condition):
                declared = job(condition)
                self.freeze([declared])
                self.dispatch(declared)
                self.native_fakes()
                with patch.object(FakeSession, condition, True):
                    result = runner.run_one(declared, self.output)
                self.assertFalse(result["complete"])
                self.assertEqual(len(FakeSession.instances[-1].calls), 1)
                self.output = self.root / "outputs" / (condition + "-next")
                self.output.mkdir()

    def test_source_failure_never_dispatches_moves(self):
        declared = job()
        self.freeze([declared])
        self.dispatch(declared)
        self.native_fakes()
        with patch.object(FakeSession, "source_failure", True):
            result = runner.run_one(declared, self.output)
        self.assertEqual(result["status"], "SOURCE_FAILURE")
        self.assertEqual(result["action_steps"], 0)
        self.assertEqual(result["source_steps"], 1000)
        self.assertEqual(FakeSession.instances[-1].calls, [])

    def test_sparse_same_clock_activation_retains_last_literal_row(self):
        session = FakeSession(SimpleNamespace(), .002, fixture="short", foot_reference_mode="stock")
        session.data.time = 2.
        recorder = runner.SparseRecorder(session)
        recorder.capture()
        session.data.eq_active[0] = False
        recorder.capture()
        session.data.eq_active[0] = True
        session.data.qvel[0] = -0.
        recorder.capture()
        self.assertEqual(len(recorder.rows), 1)
        self.assertTrue(recorder.rows[0]["eq_active"][0])
        self.assertEqual(recorder.rows[0]["qvel"].tobytes(), session.data.qvel.tobytes())

    def test_applied_force_abort_records_first_actual_terminal_pose(self):
        declared = job(record=True)
        self.freeze([declared])
        directory = self.dispatch(declared)
        self.native_fakes()

        def poisoned_step(model, data):
            fake_step(model, data)
            if FakeSession.instances[-1].calls:
                data.qfrc_applied[0] = 1.

        with patch.object(mujoco, "mj_step", side_effect=poisoned_step):
            result = runner.run_one(declared, self.output)
        self.assertFalse(result["complete"])
        self.assertIn("external or root forces", result["error"])
        self.assertEqual((result["native_steps"], result["fatigue_updates"]), (1001, 1000))
        session = FakeSession.instances[-1]
        with patch.object(mujoco.MjModel, "from_xml_string", return_value=session.model):
            _, arrays, _, _ = render_skill_sequence.load_recording(directory)
        self.assertEqual(arrays["time_s"][-1], session.data.time)
        self.assertAlmostEqual(arrays["time_s"][-1], 2.002)
        np.testing.assert_array_equal(arrays["qpos"][-1], session.data.qpos)
        self.assertAlmostEqual(arrays["qpos"][-1, 2], 1.001)

    def test_fatigue_dose_corruption_is_detected_without_extra_integration(self):
        declared = job()
        self.freeze([declared])
        self.dispatch(declared)
        self.native_fakes()
        complete = FakeManager.completed_native_step

        def incorrect(manager, before, *, applied_data=None):
            complete(manager, before, applied_data=applied_data)
            if FakeSession.instances[-1].calls:
                manager.states = {l: replace(s, stamina=1.) for l, s in manager.states.items()}

        with patch.object(FakeManager, "completed_native_step", incorrect):
            result = runner.run_one(declared, self.output)
        self.assertFalse(result["complete"])
        self.assertIn("fatigue clock/count/load/evolution", result["error"])
        self.assertEqual(FakeSession.instances[-1].native_count, 1001)

    def test_missing_quality_fatigue_count_cannot_certify_completion(self):
        declared = job()
        self.freeze([declared])
        self.dispatch(declared)
        self.native_fakes()
        summary = FakeMeter.summary

        def incomplete(meter):
            result = summary(meter)
            result["actions"]["fatigue_updates"] -= 1
            return result

        with patch.object(FakeMeter, "summary", incomplete):
            result = runner.run_one(declared, self.output)
        self.assertFalse(result["complete"])
        self.assertFalse(result["success"])
        self.assertIn("quality/fatigue", result["error"])

    def test_run_one_rejects_unregistered_or_unconfirmed_jobs_before_construction(self):
        declared = job()
        self.freeze([declared])
        with self.assertRaisesRegex(ValueError, "frozen input"):
            runner.run_one(job("foreign"), self.output)
        directory = self.dispatch(declared)
        ledger = runner.read_json(self.output / "execution.json")
        ledger["dispatched"][declared["id"]]["state"] = "unconfirmed"
        runner.write_json(self.output / "execution.json", ledger)
        with self.assertRaisesRegex(ValueError, "write-ahead dispatch"):
            runner.run_one(declared, self.output)
        self.assertFalse((directory / "attempt.json").exists())

    def test_run_one_checks_prerequisite_before_attempt_and_validates_full_config(self):
        prerequisite = job("C")
        declared = {**job(), "group": "conditional-validation", "requires_success": ["C"]}
        self.freeze([prerequisite, declared])
        directory = self.dispatch(declared)
        with self.assertRaisesRegex(ValueError, "Prerequisite is not complete"):
            runner.run_one(declared, self.output)
        self.assertFalse((directory / "attempt.json").exists())
        prior = self.output / "jobs/C"
        prior.mkdir()
        ledger = runner.read_json(self.output / "execution.json")
        for success in (False, True):
            runner.write_json(prior / "result.json", {"job": prerequisite, "complete": True, "success": success,
                "manifest_sha256": runner.file_sha(self.output / "manifest.json"), "artifacts_sha256": {}})
            ledger["dispatched"]["C"] = {"state": "complete", "job_sha256": runner.value_sha(prerequisite),
                                         "sha256": runner.file_sha(prior / "result.json")}
            runner.write_json(self.output / "execution.json", ledger)
            if not success:
                with self.assertRaisesRegex(ValueError, "no physical success"):
                    runner.run_one(declared, self.output)
                self.assertFalse((directory / "attempt.json").exists())
            else:
                self.native_fakes()
                self.assertTrue(runner.run_one(declared, self.output)["success"])


class PlanTests(TestWorkspace):
    def test_plan_freezes_inputs_and_git_baseline_without_native_import_or_compilation(self):
        (self.root / "configs").mkdir()
        originals = ["src/boulder_v1/__init__.py", *runner.MODIFIED_NATIVE_SOURCES, *[
            f"src/boulder_v1/core{i}.py" for i in range(31)]]
        paths = [*originals, "src/boulder_v1/climbing_skills.py", "src/boulder_v1/foot_reference_candidates.py",
                 "scripts/validate_climbing_skills.py", "tests/test_validate_climbing_skills.py",
                 "pyproject.toml", "requirements.txt", "requirements-ppo.in", "requirements-ppo.lock"]
        for name in paths:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# synthetic\n", encoding="ascii")
        blob = hashlib.sha1(b"blob 12\0# synthetic\n").hexdigest()
        tree = "\n".join(f"100644 blob {blob}\t{name}" for name in originals)
        config = self.root / "configs/climbing_skill_experiments.json"
        declared_jobs = [job("legacy"), *[
            {**job(f"task-{capacity}"), "task": {"left_quality": 1, "right_quality": .3},
             "profile": {"name": f"capacity-{capacity}", "grip_capacity": capacity}}
            for capacity in (850., 425., 382.5)]]
        config.write_text(json.dumps({"jobs": declared_jobs}), encoding="ascii")
        with patch.object(runner.subprocess, "run", return_value=SimpleNamespace(stdout=tree)), \
                patch.object(runner, "runtime_identity", return_value={"python": "read-only"}), \
                patch.object(mujoco.MjModel, "from_xml_string", side_effect=AssertionError("Plan compiled a model")), \
                patch.object(climbing_skills, "NativeClimbingSession", side_effect=AssertionError("Plan built a session")):
            manifest = runner.build_manifest(config, self.output)
            self.assertEqual(len([p for p in manifest["files_sha256"] if p.startswith("src/")]), 37)
            self.assertEqual(manifest["baseline_commit"], runner.BASELINE)
            self.assertEqual(manifest["format_version"], "climbing_skill_plan_v2")
            self.assertEqual(manifest["controller_version"], "bounded-foot-staged-lift-v2")
            self.assertEqual(set(manifest["experimental_native_sources"]), set(runner.MODIFIED_NATIVE_SOURCES))
            for name in runner.MODIFIED_NATIVE_SOURCES:
                self.assertEqual(manifest["experimental_native_sources"][name],
                                 {"baseline_git_blob": blob, "sha256": runner.file_sha(self.root / name)})
            self.assertEqual(manifest["config"]["jobs"], declared_jobs)
            self.assertNotIn("task", manifest["config"]["jobs"][0])
            runner.write_json(self.output / "manifest.json", manifest)
            runner.verify_manifest(self.output)
            declared_jobs[-1]["task"]["right_quality"] = .4
            config.write_text(json.dumps({"jobs": declared_jobs}), encoding="ascii")
            with self.assertRaisesRegex(ValueError, "Frozen config"):
                runner.verify_manifest(self.output)
            declared_jobs[-1]["task"]["right_quality"] = .3
            config.write_text(json.dumps({"jobs": declared_jobs}), encoding="ascii")
            for name in (*runner.MODIFIED_NATIVE_SOURCES, "scripts/validate_climbing_skills.py",
                         "tests/test_validate_climbing_skills.py"):
                source = self.root / name
                source.write_text("# experimental change\n", encoding="ascii")
                with self.assertRaisesRegex(ValueError, "Frozen config, producers"):
                    runner.verify_manifest(self.output)
                source.write_text("# synthetic\n", encoding="ascii")
            (self.root / originals[4]).write_text("changed\n", encoding="ascii")
            with self.assertRaisesRegex(ValueError, "native source"):
                runner.verify_manifest(self.output)
        # A fresh CLI process must not even import the native/ML packages.
        code = ("import sys; from scripts import validate_climbing_skills; "
                f"validate_climbing_skills.validate_config({{'jobs': {declared_jobs!r}}}); "
                "assert not any(n in sys.modules for n in ('boulder_v1','mujoco','numpy','torch','gymnasium'))")
        subprocess.run([sys.executable, "-B", "-c", code], check=True, cwd=Path(runner.__file__).resolve().parents[1])

    def test_config_limits_and_subset_do_not_shrink_preregistration(self):
        self.assertEqual(len(runner.validate_config({"jobs": [job()]} )["jobs"]), 1)
        for change in ({"jobs": [job()] * 21}, {"jobs": [job()] * 2}, {"max_wall_s": 14401},
                       {"workers": 3}, {"max_episodes": True}, {"jobs": [{**job(), "timestep": True}]}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                runner.validate_config({"jobs": [job()], **change})
        with self.assertRaises(ValueError):
            runner.checked_output(self.root / "elsewhere")

    def test_task_requires_exact_keys_and_finite_nonboolean_qualities(self):
        for task in (None, [], "left_grip_easy", {}, {"left_quality": 1.}, {"right_quality": .3},
                     {"left_quality": 1., "right_quality": .3, "extra": 1.}, *[
                         {"left_quality": value, "right_quality": .3}
                         for value in (True, False, 0, -.1, 1.01, float("nan"), float("inf"), "1", None)], *[
                         {"left_quality": 1., "right_quality": value}
                         for value in (True, False, 0, -.1, 1.01, float("nan"), float("inf"), ".3", None)]):
            with self.subTest(task=task), self.assertRaisesRegex(ValueError, "task requires"):
                runner.validate_config({"jobs": [{**job(), "task": task}]})
        config = {"jobs": [{**job(), "task": {"left_quality": 1, "right_quality": .3}}]}
        self.assertIs(runner.validate_config(config), config)

    def test_requires_success_lists_distinct_registered_ids_without_self_or_cycles(self):
        dependent = {**job(), "requires_success": ["C"]}
        config = {"jobs": [dependent, job("C")]}
        self.assertIs(runner.validate_config(config), config)
        for required in (None, "C", {}, ("C",), [True], [1], [None], [{}], ["missing"], ["C", "C"], ["eight"]):
            with self.subTest(required=required), self.assertRaisesRegex(ValueError, "requires_success"):
                runner.validate_config({"jobs": [{**dependent, "requires_success": required}, job("C")]})
        for jobs in ([dependent, {**job("C"), "requires_success": ["eight"]}],
                     [dependent, {**job("C"), "requires_success": ["D"]}, {**job("D"), "requires_success": ["eight"]}]):
            with self.subTest(jobs=jobs), self.assertRaisesRegex(ValueError, "cycle"):
                runner.validate_config({"jobs": jobs})

    def test_conditional_groups_require_nonempty_explicit_dependencies(self):
        for group in ("conditional", "conditional-continuous-validation", "conditional-capability-validation"):
            for change in ({}, {"requires_success": []}):
                with self.subTest(group=group, change=change), self.assertRaisesRegex(ValueError, "Conditional groups"):
                    runner.validate_config({"jobs": [{**job(), "group": group, **change}]})

    def test_v2_requires_both_C_checks_and_six_and_old_prose_only_configs_are_rejected(self):
        configs = Path(runner.__file__).resolve().parents[1] / "configs"
        config = json.loads((configs / "climbing_skill_revision_v2.json").read_text())
        runner.validate_config(config)
        conditional = next(j for j in config["jobs"] if j["id"] == "eight-foot-first")
        self.assertEqual(conditional["requires_success"], ["C-bounded-1ms", "C-bounded-2ms", "six-foot-first"])
        self.assertTrue(all("requires_success" not in j for j in config["jobs"] if j is not conditional))
        del conditional["requires_success"]
        for old in (config, json.loads((configs / "climbing_skill_experiments.json").read_text())):
            with self.assertRaisesRegex(ValueError, "Conditional groups"):
                runner.validate_config(old)


class FakeProcess:
    def __init__(self, target, args):
        self.target, self.args, self.exitcode = target, args, None

    def start(self):
        try:
            self.target(*self.args)
            self.exitcode = 0
        except RuntimeError:
            self.exitcode = 1

    def is_alive(self):
        return False

    def join(self, timeout=None):
        pass


class DispatchTests(TestWorkspace):
    def fake_workers(self, fail=False, successes=None):
        def execute(declared, output):
            if fail:
                raise RuntimeError("synthetic worker failure")
            runner.write_json(output / "jobs" / declared["id"] / "result.json", {"job": declared,
                "complete": True, "success": (successes or {}).get(declared["id"], True),
                "manifest_sha256": runner.file_sha(output / "manifest.json"), "artifacts_sha256": {}}, exclusive=True)
        self.enterContext(patch.object(runner, "run_one", side_effect=execute))
        self.enterContext(patch.object(runner.mp, "get_context", return_value=SimpleNamespace(Process=FakeProcess)))

    def test_selected_diagnostics_then_remaining_jobs_reuse_only_verified_records(self):
        jobs = [job("C"), job("D"), job("validation")]
        self.freeze(jobs)
        self.fake_workers()
        self.assertTrue(runner.run_jobs(self.output, ["C", "D"]))
        report = runner.read_json(self.output / "results.json")
        self.assertEqual(len(report["records"]), 3)
        self.assertFalse(report["complete"])
        self.assertTrue(report["selected_complete"])
        self.assertEqual(report["records"][2]["state"], "unattempted")
        first = runner.file_sha(self.output / "jobs/C/result.json")
        spent = report["ledger"]["wall_spent_s"]
        self.assertGreaterEqual(spent, 60.)
        self.assertTrue(runner.run_jobs(self.output))
        report = runner.read_json(self.output / "results.json")
        self.assertTrue(report["complete"])
        self.assertGreaterEqual(report["ledger"]["wall_spent_s"], spent + 60.)
        self.assertEqual(first, runner.file_sha(self.output / "jobs/C/result.json"))

    def test_failed_dispatched_work_is_spent_never_retried(self):
        jobs = [job("C"), job("D"), job("later")]
        self.freeze(jobs)
        self.fake_workers(fail=True)
        self.assertFalse(runner.run_jobs(self.output, ["C", "D"]))
        before = runner.file_sha(self.output / "jobs/C/result.json")
        report = runner.read_json(self.output / "results.json")
        self.assertEqual(report["records"][0]["state"], "unconfirmed")
        self.assertEqual(report["records"][2]["state"], "unattempted")
        self.assertFalse(runner.run_jobs(self.output))
        self.assertEqual(before, runner.file_sha(self.output / "jobs/C/result.json"))
        self.assertFalse((self.output / "jobs/later").exists())

    def test_completed_checksum_mismatch_and_unknown_ids_never_dispatch(self):
        self.freeze([job("C"), {**job(), "requires_success": ["C"]}])
        self.fake_workers()
        with self.assertRaisesRegex(ValueError, "registered"):
            runner.run_jobs(self.output, ["unknown"])
        self.assertTrue(runner.run_jobs(self.output, ["C"]))
        path = self.output / "jobs/C/result.json"
        with path.open("ab") as stream:
            stream.write(b" ")
        self.assertFalse(runner.run_jobs(self.output, ["eight"]))
        self.assertFalse((self.output / "jobs/eight").exists())

    def test_two_workers_defer_pending_prerequisites_and_skip_blocked_queue_head(self):
        required = ["C1", "C2", "six"]
        declared = {**job(), "group": "conditional-validation", "requires_success": required}
        self.freeze([declared, *[job(k) for k in required], job("control")])
        self.fake_workers()
        launched, polls = [], {}
        case = self

        class PendingProcess(FakeProcess):
            def start(self):
                name = self.args[0]["id"]
                if name == "eight":
                    ledger = runner.read_json(case.output / "execution.json")
                    case.assertTrue(all(ledger["dispatched"][k]["state"] == "complete" for k in required))
                launched.append(name)
                super().start()

            def is_alive(self):
                name = self.args[0]["id"]
                polls[name] = polls.get(name, 0) + 1
                pending = name in required and polls[name] == 1
                if pending:
                    case.assertFalse((case.output / "jobs/eight").exists())
                return pending

        with patch.object(runner.mp, "get_context", return_value=SimpleNamespace(Process=PendingProcess)), \
                patch.object(runner.time, "sleep") as sleep:
            self.assertTrue(runner.run_jobs(self.output))
        self.assertEqual(launched, ["C1", "C2", "six", "control", "eight"])
        self.assertEqual(sleep.call_count, 2)
        self.assertTrue(runner.read_json(self.output / "results.json")["complete"])

    def test_default_resume_without_jobs_requires_literal_physical_success_not_completion(self):
        required = ["C1", "C2", "six"]
        outcomes = [(k, False) for k in required] + [("six", None), ("six", 1), ("six", "true")]
        for index, (failed, success) in enumerate(outcomes):
            with self.subTest(failed=failed, success=success):
                declared = {**job(), "group": "conditional-validation", "requires_success": required}
                self.freeze([*[job(k) for k in required], declared, job("control")])
                self.manifest["config_path"] = str(self.root / "configs/climbing_skill_experiments.json")
                runner.write_json(self.output / "manifest.json", self.manifest)
                self.fake_workers(successes={failed: success})
                runner.main(["--output", str(self.output), "--resume", "--authorize-native"])
                report = runner.read_json(self.output / "results.json")
                self.assertEqual(report["errors"], [])
                self.assertFalse(report["complete"])
                self.assertFalse(report["selected_complete"])
                self.assertEqual(report["records"][3]["state"], "unattempted")
                self.assertIsNone(report["records"][3]["result"])
                self.assertEqual(report["records"][4]["state"], "complete")
                self.assertNotIn("eight", report["ledger"]["dispatched"])
                self.assertFalse((self.output / "jobs/eight").exists())
                self.assertEqual(runner.run_one.call_count, 4)
                self.output = self.root / "outputs" / f"failure-{index}-next"
                self.output.mkdir()

    def test_explicit_conditional_without_selected_or_attempted_prerequisites_stays_unattempted(self):
        required = ["C1", "C2", "six"]
        for completed in ([], ["C1", "C2"]):
            with self.subTest(completed=completed):
                declared = {**job(), "requires_success": required}
                self.freeze([*[job(k) for k in required], declared])
                self.fake_workers()
                if completed:
                    self.assertTrue(runner.run_jobs(self.output, completed))
                runner.run_one.reset_mock()
                with patch.object(runner.time, "sleep", side_effect=AssertionError("Blocked work must not spin")):
                    self.assertTrue(runner.run_jobs(self.output, ["eight"]))
                runner.run_one.assert_not_called()
                report = runner.read_json(self.output / "results.json")
                self.assertFalse(report["selected_complete"])
                self.assertEqual(report["errors"], [])
                self.assertEqual(set(report["ledger"]["dispatched"]), set(completed))
                self.assertEqual(report["records"][-1]["state"], "unattempted")
                self.assertIsNone(report["records"][-1]["result"])
                self.assertFalse((self.output / "jobs/eight").exists())
                self.output = self.root / "outputs" / "partial-next"
                self.output.mkdir(exist_ok=True)

    def test_selected_conditional_reuses_verified_successes_outside_selection_without_refunds(self):
        required = ["C1", "C2", "six"]
        declared = {**job(), "requires_success": required}
        self.freeze([declared, *[job(k) for k in required]])
        self.fake_workers()
        self.assertTrue(runner.run_jobs(self.output, required))
        before = {k: runner.file_sha(self.output / "jobs" / k / "result.json") for k in required}
        spent = runner.read_json(self.output / "execution.json")["wall_spent_s"]
        runner.run_one.reset_mock()
        self.assertTrue(runner.run_jobs(self.output, ["eight"]))
        self.assertEqual([call.args[0]["id"] for call in runner.run_one.call_args_list], ["eight"])
        report = runner.read_json(self.output / "results.json")
        self.assertTrue(report["selected_complete"])
        self.assertTrue(report["complete"])
        self.assertGreaterEqual(report["ledger"]["wall_spent_s"], spent + 60.)
        self.assertEqual(set(report["ledger"]["dispatched"]), {*required, "eight"})
        self.assertEqual(before, {k: runner.file_sha(self.output / "jobs" / k / "result.json") for k in required})

    def test_cli_requires_explicit_native_authorization(self):
        self.freeze([job()])
        with patch.object(runner, "run_jobs", side_effect=AssertionError("Unauthorized dispatch")), self.assertRaises(SystemExit):
            runner.main(["--output", str(self.output), "--resume"])

    def test_interrupted_reservation_is_spent_and_report_keeps_unattempted_jobs(self):
        jobs = [job("C"), job("later")]
        self.freeze(jobs)
        self.fake_workers()
        runner.write_json(self.output / "execution.json", {
            "manifest_sha256": runner.file_sha(self.output / "manifest.json"),
            "wall_spent_s": 0., "wall_reserved_s": 14400., "peak_rss_bytes": 0,
            "dispatched": {"C": {"state": "dispatched", "job_sha256": runner.value_sha(jobs[0])}}})
        self.assertFalse(runner.run_jobs(self.output))
        report = runner.read_json(self.output / "results.json")
        self.assertEqual(report["ledger"]["wall_spent_s"], 14400.)
        self.assertEqual(report["ledger"]["wall_reserved_s"], 0.)
        self.assertEqual([r["state"] for r in report["records"]], ["unconfirmed", "unattempted"])
        self.assertFalse((self.output / "jobs/later").exists())

    def test_prepaid_publication_overrun_exhausts_budget_and_clears_lock(self):
        self.freeze([job("C")])
        self.fake_workers()
        original, clock = runner.write_json, [0.]

        def slow(path, value, **kwargs):
            original(path, value, **kwargs)
            if path.name == "results.json":
                clock[0] += 61.

        with patch.object(runner, "write_json", side_effect=slow), \
                patch.object(runner.time, "monotonic", side_effect=lambda: clock[0]):
            self.assertFalse(runner.run_jobs(self.output))
        ledger = runner.read_json(self.output / "execution.json")
        self.assertEqual(ledger["wall_spent_s"], 14400.)
        self.assertIn("60-second", ledger["errors"][-1])
        self.assertFalse((self.output / "execution.lock").exists())

    def test_wall_and_rss_guards_stop_before_dispatch(self):
        import psutil
        for condition in ("wall", "rss"):
            with self.subTest(condition=condition):
                self.freeze([job("C")])
                self.fake_workers()
                if condition == "wall":
                    self.manifest["config"]["max_wall_s"] = 61
                clock = [0.]

                def tick():
                    clock[0] += 2.
                    return clock[0]

                process = SimpleNamespace(children=lambda recursive: [], memory_info=lambda:
                                          SimpleNamespace(rss=9 * 1024**3 if condition == "rss" else 0))
                with patch.object(runner.time, "monotonic", side_effect=tick), \
                        patch.object(psutil, "Process", return_value=process):
                    self.assertFalse(runner.run_jobs(self.output))
                self.assertFalse((self.output / "jobs/C").exists())
                report = runner.read_json(self.output / "results.json")
                self.assertEqual(report["records"][0]["state"], "unattempted")
                self.assertIn("RSS limit", report["errors"][0])
                self.output = self.root / "outputs" / (condition + "-next")
                self.output.mkdir()

    def test_slow_verify_and_dispatch_or_completion_fsync_recheck_all_resource_limits(self):
        import psutil
        original_write = runner.write_json
        for resource in ("wall", "rss", "episode"):
            for checkpoint in ("verify", "ledger_dispatch", "dispatch_receipt", "complete"):
                with self.subTest(resource=resource, checkpoint=checkpoint):
                    jobs = [job("C"), job("D"), job("later")]
                    self.freeze(jobs)
                    self.fake_workers()
                    clock, rss = [0.], [0]

                    def expire():
                        if resource == "rss":
                            rss[0] = 9 * 1024**3
                        else:
                            clock[0] = 14400. - 60. if resource == "wall" else 1800.

                    def verify(output):
                        if checkpoint == "verify" and runner.run_one.call_count == 1:
                            expire()
                        return self.manifest

                    def write(path, value, **kwargs):
                        original_write(path, value, **kwargs)
                        if (checkpoint == "ledger_dispatch" and path.name == "execution.json"
                                and value["dispatched"].get("D", {}).get("state") == "dispatched"):
                            expire()
                        if checkpoint == "dispatch_receipt" and path.name == "dispatch.json" and path.parent.name == "D":
                            expire()
                        if (checkpoint == "complete" and path.name == "execution.json"
                                and value["dispatched"].get("C", {}).get("state") == "complete"):
                            expire()

                    process = SimpleNamespace(children=lambda recursive: [], memory_info=lambda: SimpleNamespace(rss=rss[0]))
                    with patch.object(runner, "verify_manifest", side_effect=verify), \
                            patch.object(runner, "write_json", side_effect=write), \
                            patch.object(runner.time, "monotonic", side_effect=lambda: clock[0]), \
                            patch.object(psutil, "Process", return_value=process):
                        self.assertFalse(runner.run_jobs(self.output))
                    submitted = [call.args[0]["id"] for call in runner.run_one.call_args_list]
                    self.assertEqual(submitted, ["C", "D"] if checkpoint == "complete" else ["C"])
                    report = runner.read_json(self.output / "results.json")
                    self.assertIn("RSS limit", report["errors"][0])
                    self.assertEqual(report["records"][-1]["state"], "unattempted")
                    if checkpoint == "complete":
                        self.assertEqual([r["state"] for r in report["records"][:2]], ["complete", "unconfirmed"])
                    self.output = self.root / "outputs" / f"{resource}-{checkpoint}-next"
                    self.output.mkdir()


if __name__ == "__main__":
    unittest.main()
