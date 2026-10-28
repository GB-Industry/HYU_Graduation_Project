"""Fast synthetic comparison contracts: no native solves, checkpoint loads or training."""
import copy
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import gymnasium as gym
import mujoco
import numpy as np

from scripts import evaluate_skill_policies as evaluation
from scripts.evaluation_support import DeclaredEvaluationEnv, EvaluationCase
from boulder_v1.foot_reference_candidates import FootCandidateSelection
from boulder_v1.reference_candidates import CandidateSelection
from boulder_v1.schema import Affordance, BoulderScene, ClimberProfile, ContactRegion, Limb, SourceType


def config():
    return {"cases": [dict(id=name, category="limited extrapolation" if name == "low" else "training-bank control",
        scope="held_out", profile=dict(name=name,
        grip_capacity=g, grip_fatigue_rate=f, grip_recovery_rate=r), task=dict(left_quality=1., right_quality=.3),
        reference_jobs={route: f"cap-{name}-{route}" for route in "BD"})
        for name, g, f, r in (("strong", 850., .01, .05), ("weak", 425., .05, .1), ("low", 382.5, .05, .02))]}


def observation():
    obs = {k: np.zeros(shape, dtype=np.int8 if k in evaluation.old.BINARY_KEYS else np.float32)
           for k, shape in evaluation.old.SHAPES.items()}
    obs["observation_valid"][:] = 1
    obs["action_mask"][[4, 5, 6, 13, 14, 15, 25, 26, 34, 35, 36]] = 1
    return obs


def quality(n=0):
    return dict(enabled=True, available=True, timestep_s=.002,
        **{p: dict(native_intervals=count, fatigue_updates=count, duration_s=count * .002)
           for p, count in (("source", 1000), ("actions", n))})


def synthetic_scene():
    holds = ("left_hand", "left_reach_target", "right_hand", "reach_target", "left_foot", "right_foot",
             "foot_target", "right_foot_target", "unreachable_target")
    return BoulderScene(coordinate_system="Z-up", scale=1., walls=(), contact_regions=tuple(
        ContactRegion(id=h, source_type=SourceType.HOLD, position=(i * .1, 0., 1.), normal=(0., -1., 0.), friction=.9,
            affordances=frozenset((Affordance.STEP if "foot" in h else Affordance.GRASP,)),
            grip_quality=.3 if h in ("right_hand", "reach_target") else 1.) for i, h in enumerate(holds)),
        start_configuration={limb: limb.value.lower() for limb in Limb},
        goal_regions=("left_reach_target", "reach_target", "foot_target", "right_foot_target"))


def reference(row, route):
    scene = json.loads(json.dumps(synthetic_scene().to_dict()))
    xml = f'<mujoco model="{row["profile"]["name"]}"><option timestep="0.002"/><worldbody/><actuator/></mujoco>'
    sha = hashlib.sha256(xml.encode()).hexdigest()
    job = dict(id=row["reference_jobs"][route], fixture="short", foot_reference_mode="bounded", timestep=.002,
        profile=row["profile"], task=row["task"], moves=evaluation.ROUTES[route],
        goal_contacts=scene["start_configuration"] | dict(evaluation.ROUTES[route]),
        min_pelvis_rise_m=.07, record=False, group="nominal")
    moves = [dict(steps=1, success=True)] * 3 if route == "D" else [dict(steps=1, success=True), dict(steps=1, success=False)]
    steps = len(moves)
    return dict(format_version="climbing_skill_result_v1", complete=True, error=None, success=route == "D", job=job,
        fixture_inputs=dict(profile=ClimberProfile(**row["profile"]).to_dict(), scene=scene, task=row["task"], mjcf_xml=xml,
            model_xml_sha256=sha, baseline_model_xml_sha256=sha, model_binary_sha256="a" * 64),
        scene=scene, source_steps=1000, source_duration_s=2., initial_static=dict(success=True),
        initial_measurement=dict(contacts_valid=True, contacts=scene["start_configuration"]), quality=quality(steps),
        action_steps=steps, native_steps=1000 + steps, steps=steps, fatigue_updates=1000 + steps,
        successful_prefix=3 if route == "D" else 1, moves=moves,
        artifacts_sha256={})


def manifest(output):
    bank = config()
    jobs = [dict(id=f"{row['id']}-{controller}-{policy}", case={k: v for k, v in row.items() if k != "reference_jobs"},
        controller=controller, policy=policy, seed=9701,
        reference_paths={r: str(output / "refs" / row["reference_jobs"][r]) for r in "BD"})
        for row in bank["cases"] for controller in ("stock", "bounded") for policy in ("bc", "ppo")]
    return dict(output_root=str(output), limits=evaluation.LIMITS, jobs=jobs,
        case_classification={row["id"]: row["category"] for row in bank["cases"]},
        declaration_scope="EvaluationCase.scope='held_out' is a legacy API marker, not a generalization claim",
        held_out_generalization_claimed=False,
        references={r["id"]: {route: reference(r, route) for route in "BD"} for r in bank["cases"]},
        checkpoints={p: dict(decisions=n) for p, n in (("bc", 0), ("ppo", 256))})


class FakeTensor:
    def __init__(self, value):
        self.value = np.asarray(value)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.value


class FakeActor:
    instances = []

    def __init__(self, name, checkpoint):
        self.hashes, self.loaded_timesteps = {"actor_sha256": "actor", "critic_sha256": "critic"}, checkpoint["decisions"]
        self.model = SimpleNamespace(device=SimpleNamespace(type="cpu"), get_env=lambda: None,
            observation_space=SimpleNamespace(contains=lambda obs: True),
            policy=SimpleNamespace(obs_to_tensor=lambda obs: (obs, None), predict_values=lambda tensor: FakeTensor([2.5])),
            predict=Mock(return_value=(np.asarray(5), None)), learn=Mock(side_effect=AssertionError("No training")))
        self.instances.append(self)

    def start_episode(self, seed):
        assert seed == 9701

    def probabilities(self, obs, mask):
        p = np.zeros(37)
        p[[5, 13]] = [.8, .2]
        return p.tolist()


class FakeEnv:
    instances = []
    reject = True
    source_failure = False
    selection_kind = "foot"

    def __init__(self, case, controller):
        row = next(r for r in config()["cases"] if r["id"] == case.id)
        ref = reference(row, "B")
        self.case, self.calls, self.controller, self.closed = case, 0, controller, False
        self.quality = quality()
        self.base = SimpleNamespace(profile=case.profile, fixture_inputs=ref["fixture_inputs"],
            scene=synthetic_scene(), last_selection=None,
            last_foot_selection=None, reference=dict(qpos=[1.]), last_transfer=None)
        if self.selection_kind == "foot":
            self.base.last_foot_selection = FootCandidateSelection(feasible=True, selected_name="half_lateral_no_rise",
                motion=None, assessments=(), classification="synthetic", reason="diagnostic only")
        elif self.selection_kind == "hand":
            self.base.last_selection = CandidateSelection(feasible=True, selected_index=1, selected_name="neutral_yaw",
                motion=None, assessments=(), classification="synthetic", reason="diagnostic only")
        self.env = SimpleNamespace(unwrapped=self.base)
        self.instances.append(self)

    def reset(self, *, seed):
        assert seed == 9701 and not self.calls
        if self.source_failure:
            raise RuntimeError("Synthetic source failure")
        return observation(), dict(pilot=dict(source_native_steps=1000, compiled_model_sha256="a" * 64,
            initial=dict(contacts_valid=True, contact_measurement_valid=True)))

    def action_masks(self):
        assert self.calls < 12
        return observation()["action_mask"].astype(bool)

    def step(self, action):
        assert action == 5
        self.calls += 1
        terminal = self.calls == (12 if self.reject else 1)
        row = dict(action_index=action, action_label="LEFT_HAND:left_reach_target", native_intervals=0,
            status="LOCAL_REJECTION" if self.reject else "PHYSICAL_ABORT", reason="synthetic",
            preexecution_rejection=self.reject, physical_failure=not self.reject, terminated=terminal, truncated=False)
        info = dict(pilot=row, transfer_success=False)
        if terminal:
            info["pilot_episode"] = dict(goal_reached=False, evidence_valid=True, action_count=self.calls,
                physical_failure=not self.reject, pelvis_gain_m=.01, com_gain_m=.02, native_duration_s=0., rejections=self.calls)
        return observation(), -1., terminal, False, info

    def close(self):
        self.closed = True


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(dir="/tmp/opencode")))
        self.output = self.root / "outputs/comparison"
        self.output.mkdir(parents=True)
        self.enterContext(patch.object(evaluation.physical, "ROOT", self.root))
        for name in ("mj_step", "mj_forward", "mj_resetData"):
            self.enterContext(patch.object(mujoco, name, side_effect=AssertionError("Native work forbidden")))
        self.enterContext(patch.object(mujoco.MjModel, "from_xml_string", side_effect=AssertionError("No native compilation")))
        self.enterContext(patch.dict(sys.modules, {"torch": SimpleNamespace(no_grad=nullcontext),
            "scripts.train_profile_bc": SimpleNamespace(policy_hashes=lambda model: {"actor_sha256": "actor", "critic_sha256": "critic"})}))

    def run_synthetic(self, *, reject=True, failure=False, controller="stock"):
        common = manifest(self.output)
        job = next(j for j in common["jobs"] if j["controller"] == controller)
        directory = self.output / "jobs" / job["id"]
        directory.mkdir(parents=True)
        evaluation.write_json(self.output / "manifest.json", common)
        evaluation.write_json(self.output / "execution.json", dict(dispatched={job["id"]:
            dict(state="dispatched", job_sha256=evaluation.value_sha(job))}))
        with patch.object(evaluation, "verify_manifest", return_value=common), patch.object(evaluation.os, "chdir"), \
                patch.object(evaluation.old, "EvaluationPolicy", FakeActor), patch.object(evaluation, "make_env", FakeEnv), \
                patch.object(evaluation.old, "validate_loaded_model"), patch.object(FakeEnv, "reject", reject), \
                patch.object(FakeEnv, "source_failure", failure):
            result = evaluation.run_episode(job, self.output)
            with self.assertRaises(FileExistsError):
                evaluation.run_episode(job, self.output)
        self.assertEqual(result, {k: v for k, v in evaluation.read_json(directory / "result.json").items() if k != "payload_sha256"})
        return common, result

    def test_config_three_fixed_force_triplets_not_profile_labels(self):
        self.assertEqual(len(evaluation.validate_config(config())), 3)
        for kind in ("body", "force", "task", "duplicate", "extended", "oracle", "classification"):
            bad = config()
            if kind == "body":
                bad["cases"][0]["profile"]["strength_scale"] = 2.
            elif kind == "force":
                bad["cases"][0]["profile"]["grip_capacity"] = 382.5
            elif kind == "task":
                bad["cases"][1]["task"]["right_quality"] = 1.
            elif kind == "duplicate":
                bad["cases"][1]["reference_jobs"] = bad["cases"][0]["reference_jobs"]
            elif kind == "extended":
                bad["cases"][1]["fixture"] = "two_level"
            elif kind == "oracle":
                bad["cases"][1]["route_label"] = "D"
            else:
                bad["cases"][0]["category"] = "held-out generalization"
            with self.subTest(kind=kind), self.assertRaises((ValueError, TypeError)):
                evaluation.validate_config(bad)

    def test_deterministic_full_source_distribution_values_and_twelve_rejections(self):
        common, result = self.run_synthetic()
        self.assertTrue(result["complete"], result["error"])
        self.assertEqual(len(result["traces"]), 12)
        self.assertEqual(result["checkpoint_loaded_timesteps"], 0)
        source = result["source_diagnostics"]
        self.assertEqual(len(source["masked_probabilities"]), 37)
        self.assertEqual(sum(source["mask"]), 11)
        self.assertEqual(source["critic_value"], 2.5)
        self.assertEqual(source["observation"], {k: v.tolist() for k, v in observation().items()})
        foot = result["traces"][0]["post_execution"]["selections"]["last_foot_selection"]
        self.assertEqual(foot, dict(selected_name="half_lateral_no_rise", classification="synthetic", reason="diagnostic only"))
        self.assertIsInstance(FakeEnv.instances[-1].base.last_foot_selection, FootCandidateSelection)
        actor = FakeActor.instances[-1]
        actor.model.learn.assert_not_called()
        self.assertTrue(all(call.kwargs["deterministic"] is True for call in actor.model.predict.call_args_list))
        self.assertTrue(FakeEnv.instances[-1].closed)
        report = evaluation.summarize(common, [result], [])
        self.assertFalse(report["complete"])
        self.assertEqual(len(report["cells"]), 12)
        self.assertEqual(sum(c["n"] for c in report["cells"]), 1)
        self.assertIn("demo coverage", report["cells"][0]["diagnosis"])
        self.assertTrue(report["library_gate"]["strong"])
        self.assertNotIn("wilson95", report["cells"][0])
        self.assertEqual(report["case_classification"], {"strong": "training-bank control",
            "weak": "training-bank control", "low": "limited extrapolation"})
        self.assertFalse(report["held_out_generalization_claimed"])
        self.assertIn("legacy API marker", report["declaration_scope"])
        self.assertTrue(all(c["classification"] == report["case_classification"][c["case_id"]] for c in report["cells"]))

    def test_bounded_foot_selection_has_no_invented_index(self):
        _, result = self.run_synthetic(controller="bounded")
        self.assertTrue(result["complete"], result["error"])
        selection = result["traces"][0]["post_execution"]["selections"]
        self.assertIsNone(selection["last_selection"])
        self.assertEqual(selection["last_foot_selection"]["selected_name"], "half_lateral_no_rise")
        self.assertNotIn("selected_index", selection["last_foot_selection"])

    def test_source_scene_normalizes_live_tuples_against_frozen_json(self):
        common, result = self.run_synthetic()
        self.assertTrue(result["complete"], result["error"])
        self.assertIsInstance(FakeEnv.instances[-1].base.scene.to_dict()["contact_regions"][0]["position"], tuple)
        self.assertEqual(result["source"]["scene"], common["references"]["strong"]["B"]["scene"])

    def test_hand_selection_keeps_its_declared_index(self):
        with patch.object(FakeEnv, "selection_kind", "hand"):
            _, result = self.run_synthetic()
        self.assertTrue(result["complete"], result["error"])
        selection = result["traces"][0]["post_execution"]["selections"]
        self.assertIsNone(selection["last_foot_selection"])
        self.assertEqual(selection["last_selection"], dict(selected_name="neutral_yaw", selected_index=1,
            classification="synthetic", reason="diagnostic only"))

    def test_native_abort_is_complete_but_source_exception_is_not(self):
        _, result = self.run_synthetic(reject=False)
        self.assertTrue(result["complete"])
        self.assertTrue(result["episode"]["physical_failure"])
        self.assertEqual(len(result["traces"]), 1)

    def test_source_exception_has_no_invented_probabilities_or_trajectory(self):
        _, result = self.run_synthetic(failure=True)
        self.assertFalse(result["complete"])
        self.assertEqual(result["traces"], [])
        self.assertIsNone(result["source_diagnostics"])

    def test_actor_rejects_changed_abi_mask_or_mutation_without_replacement(self):
        actor = FakeActor("bc", dict(decisions=0))
        for mode in ("extended", "oracle", "mask", "mutate", "nongreedy"):
            obs = observation()
            actor.model.predict = Mock(return_value=(np.asarray(5), None))
            if mode == "extended":
                obs["holds"] = np.zeros((13, 12), dtype=np.float32)
            elif mode == "oracle":
                obs["route"] = np.zeros(1, dtype=np.float32)
            elif mode == "mask":
                obs["action_mask"][:] = 0
            elif mode == "mutate":
                def mutate(obs, **kwargs):
                    obs["qvel"][0] = 1.
                    return np.asarray(5), None
                actor.model.predict.side_effect = mutate
            else:
                actor.model.predict.return_value = np.asarray(13), None
            with self.subTest(mode=mode), self.assertRaises(RuntimeError):
                evaluation.decision(actor, obs, obs["action_mask"].astype(bool))

    def test_constructor_adapter_preserves_original_pilot_and_scope_factory(self):
        case = evaluation.validate_config(config())[2]
        class Native(gym.Env):
            observation_space = gym.spaces.Dict({})
            action_space = gym.spaces.Discrete(37)
        with patch("boulder_v1.rl_env.BoulderEnv", return_value=Native()) as native, \
                patch("scripts.evaluation_support.QualityMeter") as meter:
            env = evaluation.make_env(case, "bounded")
        self.assertIsInstance(env, DeclaredEvaluationEnv)
        self.assertIs(type(env)._audit_native, DeclaredEvaluationEnv._audit_native)
        self.assertIs(type(env).reset, DeclaredEvaluationEnv.reset)
        self.assertIs(type(env).step, DeclaredEvaluationEnv.step)
        native.assert_called_once_with(case.profile, task=case.task, foot_reference_mode="bounded", execution_mode="training",
            fatigue_enabled=True, timestep=.002, max_actions=12, max_time_s=120., record_samples=False)
        meter.assert_called_once_with(env.env)
        from boulder_v1.pretraining import make_scoped_env
        with self.assertRaises(ValueError):
            make_scoped_env(case.profile.name, case.task_name)

    def test_physical_failure_reference_admitted_but_actual_task_geometry_counts_checked(self):
        row = config()["cases"][0]
        original = reference(row, "B")
        self.assertIs(evaluation.validate_reference(original, row, "B"), original)
        for kind in ("default_task", "scene", "body", "source", "step", "prefix", "incomplete", "long"):
            bad = copy.deepcopy(original)
            if kind == "default_task":
                bad["fixture_inputs"]["task"] = dict(left_quality=1., right_quality=1.)
            elif kind == "scene":
                bad["scene"]["contact_regions"][0]["grip_quality"] = .2
            elif kind == "body":
                bad["fixture_inputs"]["profile"]["strength_scale"] = 2.
            elif kind == "source":
                bad["source_steps"] = 999
            elif kind == "step":
                bad["steps"] += 1
            elif kind == "prefix":
                bad["successful_prefix"] += 1
            elif kind == "incomplete":
                bad["complete"] = False
            else:
                bad["job"]["fixture"] = "two_level"
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                evaluation.validate_reference(bad, row, "B")
        a, b = reference(row, "B"), reference(config()["cases"][1], "D")
        self.assertEqual(evaluation.xml_physics(a["fixture_inputs"]["mjcf_xml"]), evaluation.xml_physics(b["fixture_inputs"]["mjcf_xml"]))
        self.assertNotEqual(evaluation.xml_physics('<mujoco><option timestep="0.001"/></mujoco>'), evaluation.xml_physics(a["fixture_inputs"]["mjcf_xml"]))

    def test_real_cap_jobs_require_all_four_postroute_contacts(self):
        bank = evaluation.old.read_json(evaluation.ROOT / "configs/skill_policy_cases.json")
        self.assertEqual(bank, config())
        declared = evaluation.old.read_json(evaluation.ROOT / "configs/climbing_skill_experiments.json")
        for row in bank["cases"]:
            for route in "BD":
                original = reference(row, route)
                original["job"] = next(j for j in declared["jobs"] if j["id"] == row["reference_jobs"][route])
                self.assertIs(evaluation.validate_reference(original, row, route), original)
                self.assertEqual(set(original["job"]["goal_contacts"]), {limb.value for limb in Limb})
                self.assertEqual(original["job"]["goal_contacts"]["LEFT_FOOT"], "left_foot")
                for mode in ("missing_goal", "changed_goal", "missing_start", "partial_start", "unknown_hold"):
                    bad = copy.deepcopy(original)
                    if mode == "missing_goal":
                        del bad["job"]["goal_contacts"]["LEFT_FOOT"]
                    elif mode == "changed_goal":
                        bad["job"]["goal_contacts"]["LEFT_FOOT"] = "foot_target"
                    elif mode == "missing_start":
                        del bad["scene"]["start_configuration"]
                    elif mode == "partial_start":
                        del bad["scene"]["start_configuration"]["LEFT_HAND"]
                    else:
                        bad["scene"]["start_configuration"]["LEFT_FOOT"] = "not-a-hold"
                    with self.subTest(case=row["id"], route=route, mode=mode), self.assertRaises(ValueError):
                        evaluation.validate_reference(bad, row, route)
                changed = copy.deepcopy(original)
                changed["scene"]["start_configuration"]["LEFT_FOOT"] = "foot_target"
                changed["job"]["goal_contacts"]["LEFT_FOOT"] = "foot_target"
                self.assertIs(evaluation.validate_reference(changed, row, route), changed)


class PlanningTests(unittest.TestCase):
    def test_lazy_import_has_no_checkpoint_native_or_training_imports(self):
        code = ("import sys; from scripts import evaluate_skill_policies as e; "
                "assert not any(n in sys.modules for n in ('torch', 'mujoco', 'numpy', 'sb3_contrib')); "
                "assert e.SEED == 9701 and e.LIMITS['workers'] == 1")
        result = subprocess.run([sys.executable, "-B", "-c", code], cwd=evaluation.ROOT,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}, capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_plan_binds_only_six_completed_refs_and_both_historical_models_without_load(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as folder:
            root = Path(folder)
            study, output, cfg = root / "outputs/physical", root / "outputs/comparison", root / "configs/cases.json"
            study.mkdir(parents=True)
            cfg.parent.mkdir()
            cfg.write_text(json.dumps(config()))
            refs = [reference(row, r) for row in config()["cases"] for r in "BD"]
            producer = root / "producer.py"
            producer.write_text("# synthetic frozen producer\n")
            native = dict(active_root=str(root), output_root=str(study), config_path=str(cfg),
                files_sha256={"producer.py": evaluation.file_sha(producer)},
                config=dict(jobs=[r["job"] for r in refs] + [dict(id="unattempted-other-14")]))
            pm = copy.deepcopy(native)
            evaluation.write_json(study / "manifest.json", pm)
            dispatched = {}
            for ref in refs:
                directory = study / "jobs" / ref["job"]["id"]
                directory.mkdir(parents=True)
                ref["manifest_sha256"] = evaluation.file_sha(study / "manifest.json")
                evaluation.write_json(directory / "result.json", ref)
                evaluation.write_json(directory / "dispatch.json", dict(job=ref["job"]))
                dispatched[ref["job"]["id"]] = dict(state="complete", job_sha256=evaluation.value_sha(ref["job"]), sha256=evaluation.file_sha(directory / "result.json"))
            evaluation.write_json(study / "execution.json", dict(dispatched=dispatched,
                manifest_sha256=evaluation.file_sha(study / "manifest.json")))
            with patch.object(evaluation, "ROOT", root), patch.object(evaluation.physical, "build_manifest", return_value=native), \
                    patch.object(evaluation.old, "freeze_core", return_value={}) as core, \
                    patch.object(evaluation.old, "freeze_artifacts", return_value=({"bc": dict(decisions=0), "ppo": dict(decisions=256)}, [])), \
                    patch.object(evaluation.old, "runtime_guard", return_value={}), patch.object(evaluation.old, "validate_freeze"), \
                    patch.object(evaluation.old, "EvaluationPolicy", side_effect=AssertionError("No checkpoint load")), \
                    patch.object(evaluation, "make_env", side_effect=AssertionError("No native model")):
                common = evaluation.build_manifest(cfg, study, evaluation.old.ARTIFACT_ROOT, output)
                self.assertEqual(core.call_args.args[:2], (evaluation.old.ARTIFACT_ROOT,) * 2)
                self.assertEqual(len(common["jobs"]), 12)
                self.assertEqual({j["seed"] for j in common["jobs"]}, {9701})
                self.assertEqual(set(common["checkpoints"]), {"bc", "ppo"})
                self.assertEqual(common["case_classification"], {"strong": "training-bank control",
                    "weak": "training-bank control", "low": "limited extrapolation"})
                self.assertFalse(common["held_out_generalization_claimed"])
                self.assertFalse(output.exists())
                self.assertTrue(all(str(study / "jobs" / r["job"]["id"] / "result.json") in common["files_sha256"] for r in refs))
                directory = study / "jobs" / refs[-1]["job"]["id"]
                (directory / "result.json").unlink()
                with self.assertRaises(FileNotFoundError):
                    evaluation.build_manifest(cfg, study, evaluation.old.ARTIFACT_ROOT, output)

    def test_plan_rejects_incomplete_or_stale_runner_source_and_runtime_freezes(self):
        sources = [str(p.relative_to(evaluation.ROOT)) for p in (evaluation.ROOT / "src").rglob("*.py")]
        self.assertTrue({"src/boulder_v1/reference_control.py", "src/boulder_v1/contact_motion.py",
                         "src/boulder_v1/__init__.py"} <= set(sources))
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as folder:
            root = Path(folder)
            study, output, cfg = root / "outputs/physical", root / "outputs/comparison", root / "configs/cases.json"
            study.mkdir(parents=True)
            cfg.parent.mkdir()
            cfg.write_text(json.dumps(config()))
            paths = [*sources, "scripts/validate_climbing_skills.py", "scripts/evaluate_skill_policies.py"]
            for name in paths:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("# synthetic frozen source\n")
            native = dict(active_root=str(root), output_root=str(study), config_path=str(cfg), config=dict(jobs=[]),
                files_sha256={name: evaluation.file_sha(root / name) for name in paths}, runtime=dict(python="synthetic"))
            for mode in ("missing_source", "missing_runner", "changed_runner", "runtime"):
                frozen = copy.deepcopy(native)
                if mode == "missing_source":
                    del frozen["files_sha256"]["src/boulder_v1/foot_reference_candidates.py"]
                elif mode == "missing_runner":
                    del frozen["files_sha256"]["scripts/validate_climbing_skills.py"]
                elif mode == "changed_runner":
                    frozen["files_sha256"]["scripts/validate_climbing_skills.py"] = "b" * 64
                else:
                    frozen["runtime"]["python"] = "old-runtime"
                evaluation.write_json(study / "manifest.json", frozen)
                with self.subTest(mode=mode), patch.object(evaluation, "ROOT", root), \
                        patch.object(evaluation.physical, "build_manifest", return_value=native), \
                        patch.object(evaluation.old, "freeze_core", side_effect=AssertionError("Reject before artifact checks")), \
                        self.assertRaisesRegex(RuntimeError, "refreeze.*current runner.*complete source inventory"):
                    evaluation.build_manifest(cfg, study, evaluation.old.ARTIFACT_ROOT, output)
                self.assertFalse(output.exists())

    def test_invalid_execution_ledger_releases_lock_without_dispatch_or_overwrite(self):
        for contents in ('{"dispatched": {}}', '{not json'):
            with self.subTest(contents=contents), tempfile.TemporaryDirectory(dir="/tmp/opencode") as folder:
                output = Path(folder)
                common = manifest(output)
                evaluation.write_json(output / "manifest.json", common)
                ledger = output / "execution.json"
                ledger.write_text(contents)
                with patch.object(evaluation, "verify_manifest", return_value=common), \
                        patch.object(evaluation, "ProcessPoolExecutor", side_effect=AssertionError("No dispatch")) as pool:
                    self.assertFalse(evaluation.run_jobs(output))
                pool.assert_not_called()
                self.assertEqual(ledger.read_text(), contents)
                self.assertFalse((output / "execution.lock").exists())
                self.assertFalse((output / "jobs").exists())

    def test_watchdogs_and_slow_dispatch_io_never_start_more_than_one_job(self):
        for mode in ("timeout", "rss", "wall", "dispatch_io", "previous_reservation"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory(dir="/tmp/opencode") as folder:
                output, clock = Path(folder), [0.]
                common = manifest(output)
                evaluation.write_json(output / "manifest.json", common)
                if mode == "previous_reservation":
                    evaluation.write_json(output / "execution.json", dict(manifest_sha256=evaluation.file_sha(output / "manifest.json"),
                        wall_spent_s=100., wall_reserved_s=7100., peak_rss_bytes=0, dispatched={}))
                def poll(timeout):
                    clock[0] = {"timeout": 1800., "rss": 1., "wall": 7140.}[mode]
                    raise evaluation.TimeoutError()
                pool = SimpleNamespace(submit=Mock(return_value=SimpleNamespace(result=poll)))
                original_write = evaluation.write_json
                def persist(path, value, **kwargs):
                    original_write(path, value, **kwargs)
                    if mode == "dispatch_io" and path.name == "execution.json" and value["dispatched"]:
                        clock[0] = 7140.
                with patch.object(evaluation, "verify_manifest", return_value=common), \
                        patch.object(evaluation.time, "monotonic", side_effect=lambda: clock[0]), \
                        patch.object(evaluation.old, "process_tree_rss", side_effect=lambda:
                            {"rss_bytes": 9 * 1024**3 if mode == "rss" and clock[0] else 1}), \
                        patch.object(evaluation, "ProcessPoolExecutor", return_value=pool) as factory, \
                        patch.object(evaluation.old, "shutdown_pool", return_value=[]) as shutdown, \
                        patch.object(evaluation, "write_json", side_effect=persist):
                    self.assertFalse(evaluation.run_jobs(output))
                self.assertLessEqual(pool.submit.call_count, 1)
                if mode in ("dispatch_io", "previous_reservation"):
                    pool.submit.assert_not_called()
                if mode != "previous_reservation":
                    self.assertEqual(factory.call_args.kwargs["max_workers"], 1)
                    self.assertEqual(factory.call_args.kwargs["mp_context"].get_start_method(), "spawn")
                    self.assertTrue(shutdown.call_args.kwargs["abort"])
                    ledger = evaluation.read_json(output / "execution.json")
                    self.assertGreaterEqual(ledger["wall_spent_s"], clock[0] + 60.)
                    self.assertFalse(evaluation.read_json(output / "report.json")["complete"])
                    self.assertEqual(len(ledger["dispatched"]), 1)
                    with patch.object(evaluation, "verify_manifest", return_value=common), \
                            patch.object(evaluation, "ProcessPoolExecutor", side_effect=AssertionError("Never retry spent dispatch")):
                        self.assertFalse(evaluation.run_jobs(output))
                self.assertFalse((output / "execution.lock").exists())


if __name__ == "__main__":
    unittest.main()
