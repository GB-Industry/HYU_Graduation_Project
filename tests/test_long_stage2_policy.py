"""Synthetic seals, fake restores and CPU arithmetic only. No engine/account runs."""
import ast
from collections import namedtuple
from contextlib import nullcontext
from copy import deepcopy
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace as S
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import long_stage2_policy as p, long_stage2_worker as w

spec = importlib.util.spec_from_file_location("_long_policy_test_legacy", ROOT/"tests/test_stage2_policy.py")
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)


class Layouts:
    """Deterministic fake geometry registry, not a physical qualification."""
    def contract(self):
        return dict(candidate_schema="weight_shift_layout_candidate_v2", family="bilateral_layouts_v1",
            foundation=dict(source_bank="fake-foundation.json"), candidate_regions=[
                dict(id="anchor15", partition="train"), dict(id="validation15", partition="validation"),
                dict(id="test15", partition="test")])

    def layout_candidate(self, scene, region, seed=None):
        partition = next(r["partition"] for r in self.contract()["candidate_regions"] if r["id"] == region)
        return dict(schema="weight_shift_layout_candidate_v2", family="bilateral_layouts_v1", region_id=region,
            partition=partition, randomization_seed=seed, geometry_id=w._digest([scene, region, seed]),
            source_base_scene=deepcopy(scene), scene=deepcopy(scene))

    def assert_layout_split(self, layouts):
        for layout in layouts:
            expected = self.layout_candidate(layout["source_base_scene"], layout["region_id"], layout["randomization_seed"])
            if any(layout.get(k) != v for k, v in expected.items()):
                raise ValueError("Fake V2 geometry/split mismatch")


def weights(count=17.):
    rng = np.random.default_rng(714)
    result = {k: rng.normal(0., .06, size=shape).astype(np.float32) for k, shape in p.ARRAY_SHAPES.items()}
    result.update(stats_count=np.asarray(count, np.float32), stats_m2=np.linspace(0., 50., 671, dtype=np.float32),
        actor_mean_bound=np.asarray(2., np.float32), actor_b=np.linspace(-5., 5., 26, dtype=np.float32))
    return result


def mirrored_fixtures(test):
    """Analytic FK and mirrored measurements only, never engine admission."""
    from boulder_v1.weight_shift_posture import _frames, _root_rotation
    left = list(test.fixture("LEFT_FOOT", "unload"))
    model, data, scene, profile, bank, pose, measurement, state = left
    polar, limb, hold = np.array([-1., 1., 1.]), [1, 0, 3, 2], [2, 3, 0, 1]
    names = tuple(model.joint(i).name for i in range(25))
    joint = np.array([names.index("right_"+name[5:]) if name.startswith("left_") else
        names.index("left_"+name[6:]) if name.startswith("right_") else i for i, name in enumerate(names)])
    signs = np.array([-1. if name.endswith(("_roll", "_yaw")) else 1. for name in names])
    model.actuator_gear = np.full((25, 1), 100.)
    model.jnt_range = np.tile([-3., 3.], (25, 1))
    rng = np.random.default_rng(620)
    cold = np.r_[[.01, -.3, .9], [.97, .03, -.1, .2], rng.uniform(-.12, .12, 25)]
    cold[3:7] /= np.linalg.norm(cold[3:7])
    q = cold.copy()
    q[0] += .006
    q[7:] += rng.uniform(-.01, .01, 25)
    rotation = _root_rotation(q[3:7], np)
    hands, _, feet, shoes = _frames(q[:3], rotation, q[7:], np)
    cold_feet = _frames(cold[:3], _root_rotation(cold[3:7], np), cold[7:], np)[2]
    old_centers = data.geom_xpos[2:4].copy()
    local_contacts = [[(np.asarray(c.point)-old_centers[f])/model.geom_size[f+2]
        for c in measurement["feet"][test.schema.Limb(name)]["sensor"].contacts] for f, name in enumerate(p.legacy.LIMBS[2:])]
    pose["qpos"] = cold.tolist()
    data.qpos, data.qvel = q, np.linspace(-.01, .01, 31)
    data.qfrc_actuator = np.r_[np.zeros(6), np.linspace(-10., 10., 25)]
    data.xpos[1], data.xmat[1] = q[:3], rotation.reshape(9)
    data.subtree_com[1] = q[:3]+rotation@np.array([0., .01, .12])
    data.site_xpos[:4] = np.concatenate((hands, feet))
    data.geom_xpos[:2] = hands
    data.geom_xpos[2:4] = feet+np.einsum("fij,j->fi", shoes, [0., .02, -.01])
    data.geom_xmat[2:4] = shoes.reshape(2, 9)
    for f, name in enumerate(p.legacy.LIMBS[2:]):
        for contact, local in zip(measurement["feet"][test.schema.Limb(name)]["sensor"].contacts, local_contacts[f]):
            point = data.geom_xpos[f+2]+shoes[f]@(local*model.geom_size[f+2])
            for raw in measurement["native_contacts"]:
                if f+2 in raw["geom_ids"] and np.array_equal(raw["point_world_m"], contact.point):
                    raw["point_world_m"] = point.copy()
            contact.point = point
    state.update(reference=q[7:]+.01, rate=data.qvel[6:].copy(), commands=np.array([.03, .42, .004]),
        raw_action=np.array([.2, -.3, .7]), cold_foot_positions=cold_feet,
        mapper_target_reference=q[7:]+.02, mapper_virtual_root_position=cold[:3]+[.03, 0., 0.])
    right = deepcopy(left)
    rm, rd, rs, rp, rb, rpose, measurement_r, state_r = right

    def mirrored_pose(value):
        return np.r_[np.asarray(value)[:3]*polar, np.asarray(value)[3:7]*[1., 1., -1., -1.], np.asarray(value)[7:][joint]*signs]

    rpose["qpos"] = mirrored_pose(cold).tolist()
    rd.qpos = mirrored_pose(q)
    rd.qvel = np.r_[data.qvel[:3]*polar, data.qvel[3:6]*-polar, data.qvel[6:][joint]*signs]
    rd.qfrc_actuator = np.r_[np.zeros(6), data.qfrc_actuator[6:][joint]*signs]
    R = _root_rotation(rd.qpos[3:7], np)
    rh, _, rf, rr = _frames(rd.qpos[:3], R, rd.qpos[7:], np)
    rd.site_xpos[:4] = np.concatenate((rh, rf))
    rd.site_xpos[4:8], rd.site_xpos[8:12] = data.site_xpos[4:8][hold]*polar, data.site_xpos[8:12][hold]*polar
    rd.geom_xpos[:4] = data.geom_xpos[:4][limb]*polar
    rd.geom_xpos[4:8] = data.geom_xpos[4:8][hold]*polar
    rd.geom_xmat[2:4] = rr.reshape(2, 9)
    rd.xpos[1], rd.xmat[1] = rd.qpos[:3], R.reshape(9)
    rd.subtree_com[1] = data.subtree_com[1]*polar
    np.testing.assert_allclose(rd.site_xpos[:4], data.site_xpos[:4][limb]*polar, atol=1e-14)
    np.testing.assert_allclose(rr, np.diag(polar)@shoes[[1, 0]]@np.diag(polar), atol=1e-14)
    regions = [deepcopy(scene.contact_regions[i]) for i in hold]
    for i, region in enumerate(regions):
        region.id = p.legacy.HOLDS[i]
        region.position, region.normal = np.asarray(region.position)*polar, np.asarray(region.normal)*polar
    rs.contact_regions = regions
    for key in ("reference", "rate", "mapper_target_reference", "cached_low_Nm", "cached_high_Nm", "cached_feedforward_Nm"):
        state_r[key] = np.asarray(state[key])[joint]*signs
    state_r["previous_action"] = np.r_[state["previous_action"][:25][joint]*signs, state["previous_action"][25]]
    state_r["stamina"] = state["stamina"][[1, 0]]
    state_r["commands"], state_r["raw_action"] = state["commands"]*polar, state["raw_action"]*polar
    state_r["mapper_virtual_root_position"] = state["mapper_virtual_root_position"]*polar
    state_r["cold_foot_positions"] = _frames(np.asarray(rpose["qpos"])[:3], _root_rotation(np.asarray(rpose["qpos"])[3:7], np), np.asarray(rpose["qpos"])[7:], np)[2]
    state_r["target_foot"] = "RIGHT_FOOT"
    for key in ("separated", "support_ticks"):
        if key in state:
            state_r[key] = np.asarray(state[key])[limb]
    if "forbidden" in state:
        state_r["forbidden"] = np.asarray(state["forbidden"])[limb][:, hold]
    if "release_ticks" in state:
        state_r["release_ticks"] = np.asarray(state["release_ticks"])[[1, 0]]
    hold_map = {p.legacy.HOLDS[i]: p.legacy.HOLDS[hold[i]] for i in range(4)}
    for kind in ("hands", "feet"):
        measurement_r[kind] = {test.schema.Limb(p.legacy.LIMBS[limb[p.legacy.LIMBS.index(getattr(key, "value", key))]]): deepcopy(record)
            for key, record in measurement[kind].items()}
    for record in measurement_r["hands"].values():
        record["equality_force_world_on_actor_N"] *= polar
    for key, record in measurement_r["feet"].items():
        for contact in record["sensor"].contacts:
            contact.point = np.asarray(contact.point)*polar
            contact.shoe_geom = key.value.lower()+"_geom"
            contact.region_id = hold_map[contact.region_id]
            contact.surface_geom = "geom_"+hold_map[contact.surface_geom.removeprefix("geom_")]
    measurement_r["external_world_on_actor_N"] = measurement["external_world_on_actor_N"][limb]*polar
    for row in measurement_r["native_contacts"]:
        row["point_world_m"] = np.asarray(row["point_world_m"])*polar
        row["geom_ids"] = tuple(limb[g] if g < 4 else 4+hold[g-4] for g in row["geom_ids"])
    return tuple(left), tuple(right)


class Account:
    """Temporary synthetic producer receipts; no real supervisor or account IO."""
    def __init__(self, directory, test, task_goal="redistribution"):
        self.directory, self.jobs, self.get_calls = Path(directory), {}, []
        self.api = Layouts()
        test.enterContext(patch.object(w, "_curriculum", return_value=self.api))
        self.foundation = self.directory/"fake-foundation.json"
        test.enterContext(patch.object(w, "_historical", return_value=self.foundation))
        scene, xml = old.scene_document(), "<synthetic-only/>"
        digest = w.core.hashlib.sha256(xml.encode()).hexdigest()
        self.foundation.write_text(json.dumps(dict(fixture_metadata=dict(scene=scene), physical_parameters=p.legacy.BASELINE,
            model_xml_sha256=digest)))
        layout = self.api.layout_candidate(scene, "anchor15")
        layout.update(model_sha256=digest, profile_sha256=w._digest(p.legacy.BASELINE))
        self.bank = dict(schema="stage1_pose_bank_v1", fixture="symmetric_slope15", layout=layout,
            physical_parameters=deepcopy(p.legacy.BASELINE), model_xml_sha256=digest,
            fixture_metadata=dict(scene=scene, mjcf_xml=xml, model_xml_sha256=digest, profile=deepcopy(p.legacy.BASELINE)),
            controller=dict(action_scale=.25, reference_velocity_scale=0, allocation_period_intervals=50, nominal_feet_fraction=.8),
            starts=[dict(id="fake-start", split="train", qpos=[0., 0., 1., 1., *([0.]*28)],
                preload=[2.]*25, stance_feedforward=[4.]*25)], reward=dict(pelvis_goal_z=.75, reach_s=4.))
        self.goal = task_goal
        self.checkpoint = "checkpoint-0000000001"
        self.c = dict(operation="export", mode="pose_opt", checkpoint_job="train", checkpoint=self.checkpoint,
            bank_job="bank", fixture="symmetric_slope15", layout_id="anchor15", layout_seed=None,
            task_goal=task_goal, phase="validation", target_foot="LEFT_FOOT", decisions=50, candidate=0)
        layout_blocks, offset = {"bilateral_task": [0, 36]}, 36
        for name, size in p.legacy.OBSERVATION_BLOCKS:
            layout_blocks[name] = [offset, offset+size]
            offset += size
        descriptor = p.controller_descriptor(task_goal)
        # Read the expected reward literal from the implementation's contract
        # builder via a capturing fake binding, then use the REAL worker binding.
        captured = []
        qualified = dict(stage="bilateral_shift", task_goal=task_goal, qualified_layouts=[layout],
            trained_geometry_ids=[layout["geometry_id"]], jobs=["train"], completed_rollouts=1)
        overrides = dict(collision_mode="native", ccd_tolerance=1e-6, native_ccd_tolerance=1e-6,
            disableflags=0, native_disableflags=0)
        dummy = dict(schema="boulder_gpu_learner_v1", dynamics_state_saved=False,
            config=dict(mode="scratch", active_actions=descriptor["active_actions"], actor_mean_bound=2.),
            contracts=dict(environment=dict(task_goal=task_goal, gpu_option_overrides=overrides)), curriculum=qualified)
        facade = S(**vars(w))
        def capture(env, supervisor):
            captured.append(env)
            return {}
        facade.binding = capture
        with test.assertRaises(ValueError):
            p._contracts(dummy, self.bank, facade, self)
        self.contracts = w.binding(captured[0], self)
        self.manifest = dummy | dict(contracts=self.contracts)
        self.a = weights()
        self.restored = old.learner(self.a)
        self.seal("bank", "gpu_validate", "validate", {"validated-bank.json": self.bank})
        self.seal_training()
        self.output = self.directory/"export"
        self.output.mkdir()
        job = dict(id="export", config=self.c, state="running", output=str(self.output))
        self.jobs["export"] = job
        self.checks, self.loads = [], []
        self.budget = S(job=job, check=lambda: self.checks.append(True))

    def get(self, identity):
        self.get_calls.append(identity)
        if identity not in self.jobs:
            raise ValueError("Unknown synthetic producer")
        return deepcopy(self.jobs[identity])

    def seal(self, identity, mode, operation, files, **config):
        output = self.directory/identity
        output.mkdir(exist_ok=True)
        for name, value in files.items():
            path = output/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(value) if isinstance(value, bytes) else path.write_text(json.dumps(value))
        self.jobs[identity] = dict(id=identity, config=dict(self.c, mode=mode, operation=operation, **config),
            state="succeeded", output=str(output), details=dict(files={name: p._sha(output/name) for name in files}))

    def seal_training(self, **evidence_changes):
        state = b"fake checkpoint; only fake load_checkpoint may consume it"
        self.manifest["state_sha256"] = w.core.hashlib.sha256(state).hexdigest()
        result = dict(complete=True, BC_attempts=0, teacher_targets=False, imitation=False,
            task_goal=self.goal, curriculum=deepcopy(self.manifest["curriculum"]), contracts=deepcopy(self.manifest["contracts"]))
        self.seal("train", "gpu_train", "train", {self.checkpoint+"/manifest.json": self.manifest,
            self.checkpoint+"/state.npz": state, "result.json": result | evidence_changes})

    def export(self, test):
        fake_jax = ModuleType("jax")
        fake_jax.devices = lambda kind: ["cpu"] if kind == "cpu" else test.fail("GPU forbidden")
        fake_jax.default_device = lambda device: nullcontext()
        fake_g = ModuleType("boulder_v1.gpu_learning")
        def load(path, *, expected_contracts):
            self.loads.append(deepcopy(expected_contracts))
            test.assertEqual(expected_contracts, self.contracts)
            return self.restored, S(**self.manifest["config"]), deepcopy(self.manifest)
        fake_g.load_checkpoint = load
        package = old.pure_package()
        package.gpu_learning = fake_g
        def imports(name, *args, **kwargs):
            return old.IMPORT(name, *args, **kwargs) if name == "jax" else old.no_engines(name, *args, **kwargs)
        with patch.dict(sys.modules, {"jax": fake_jax, "boulder_v1": package, "boulder_v1.gpu_learning": fake_g}), \
                patch("builtins.__import__", side_effect=imports):
            result = p.export(self.c, self.budget, self.output, self)
        self.seal("export", "pose_opt", "export", {"result.json": result})
        self.jobs["export"]["details"]["files"].update(result["files"])
        return result


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("builtins.__import__", side_effect=old.no_engines))
        self.enterContext(patch.dict(sys.modules, {"boulder_v1": old.pure_package()}))
        self.schema = old.module("boulder_v1.schema", ROOT/"src/boulder_v1/schema.py")
        self.geometry = old.module("boulder_v1.contact_geometry", ROOT/"src/boulder_v1/contact_geometry.py")
        self.symmetry = old.module("boulder_v1.bilateral_symmetry", ROOT/"src/boulder_v1/bilateral_symmetry.py")

    def fixture(self, foot="LEFT_FOOT", goal="redistribution"):
        fixture = old.PureTests()
        fixture.schema = self.schema
        args = fixture.fixture(foot)
        state, measurement = args[-1], args[-2]
        state.update(task_goal=goal, cold_foot_positions=np.array([[-.2, -.1, .3], [.25, -.05, .32]]),
            intervals=1030, target_force_initial_N=80., target_force_applied_N=35., target_force_endpoint_N=23.,
            redistribution_ticks=202, unload_ticks=0, three_support_ready=True)
        if goal == "unload":
            state["commands"][2], state["raw_action"][2] = .004, .7
        for f, name in enumerate(p.legacy.LIMBS[2:]):
            measurement["feet"][self.schema.Limb(name)].update(source_normal_N=23.+4*f, contacts=5, gap_m=.0001)
        return args

    def test_descriptor_matches_actual_GPU_source_exact_JSON_without_imports(self):
        for goal in ("redistribution", "unload"):
            owner = S(active_actions=2 if goal == "redistribution" else 3,
                target_ratio=.5 if goal == "redistribution" else 0., target_foot="per_world_LEFT_FOOT_or_RIGHT_FOOT",
                reference_tau_s=1.5, weight_shift_action_scale=.25, weight_shift_stiffness_scale=3., dt=.002)
            model = self.fixture()[0]
            owner.motor_names = [model.joint(i).name for i in range(25)]
            namespace = dict(self=owner, task_goal=goal, target_foot=owner.target_foot, math=math, ALLOCATION_PERIOD=50)
            for filename, classname in (("gpu_weight_shift_env.py", "GpuWeightShiftEnv"),
                    ("gpu_bilateral_shift_env_v2.py", "GpuBilateralShiftEnv"),
                    ("gpu_bilateral_goal_env_v5.py", "GpuBilateralShiftEnv"),
                    ("gpu_bilateral_shift_env.py", "GpuBilateralShiftEnv")):
                tree = ast.parse((ROOT/"src/boulder_v1"/filename).read_text())
                constant = next(node.value for node in tree.body if isinstance(node, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == "CONTROLLER_VERSION" for t in node.targets))
                namespace["CONTROLLER_VERSION"] = ast.literal_eval(constant)
                cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == classname)
                for node in cls.body:
                    if isinstance(node, ast.Assign):
                        for target in node.targets:
                            if isinstance(target, ast.Name) and target.id == "orientation_damping":
                                setattr(owner, target.id, ast.literal_eval(node.value))
                init = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
                for node in init.body:
                    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "reflection" for t in node.targets):
                        namespace["reflection"] = eval(compile(ast.Expression(node.value), filename, "eval"), namespace)
                expression = next(node.value for node in init.body if isinstance(node, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == "descriptor" for t in node.targets))
                descriptor = eval(compile(ast.Expression(expression), filename, "eval"), namespace)
                namespace["descriptor"] = descriptor
                for node in init.body:
                    if (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute)
                            and isinstance(node.value.func.value, ast.Name) and node.value.func.value.id == "descriptor"):
                        exec(compile(ast.Module(body=[node], type_ignores=[]), filename, "exec"), namespace)
                owner.contracts = dict(controller=descriptor)
            self.assertEqual(namespace["CONTROLLER_VERSION"], "boulder_gpu_bilateral_canonical_right_supportward_pose_v6")
            self.assertEqual(descriptor["revision"], 6)
            self.assertEqual(json.dumps(p.controller_descriptor(goal), sort_keys=True), json.dumps(descriptor, sort_keys=True))
            self.assertIsNone(descriptor["ankle_damping_cap_Nm_s_rad"])
            self.assertEqual(descriptor["motor_prior_filter"], dict(enabled=False))
            self.assertEqual(descriptor["foot_tracking"]["orientation_kd_Nm_s_rad"], 2.)

    def test_absolute_goals_slew_each_2ms_and_zero_recovers_instead_of_holding(self):
        for goal in ("redistribution", "unload"):
            for sign in (-1., 1.):
                command, actor = np.array([0., 1., 0.]), np.r_[.3, .7, .4, np.zeros(23)]
                np.testing.assert_array_equal(p.decode_rates(np.zeros(26), command, sign, goal), 0.)
                original = actor.copy()
                for _ in range(1000):
                    before = command.copy()
                    rates = p.decode_rates(actor, command, sign, goal)
                    command += .002*np.array([.025, -.5, .01])*rates
                    self.assertTrue(np.all(np.abs(command-before) <= .002*np.array([.025, .5, .01])+1e-15))
                np.testing.assert_allclose(command, [sign*.024, .3, .004 if goal == "unload" else 0.], atol=1e-14)
                np.testing.assert_allclose(p.decode_rates(actor, command, sign, goal), 0., atol=1e-12)
                np.testing.assert_array_equal(actor, original)
                recovery = p.decode_rates(np.zeros(26), command, sign, goal)
                self.assertEqual(recovery[0], -sign)
                self.assertEqual(recovery[1], -1.)
                for _ in range(1000):
                    command += .002*np.array([.025, -.5, .01])*p.decode_rates(np.zeros(26), command, sign, goal)
                np.testing.assert_allclose(command, [0., 1., 0.], atol=1e-14)
        np.testing.assert_array_equal(p.decode_rates(np.r_[-1., 2., 1.5, np.zeros(23)], [0., 1., 0.], 1., "unload"), [0., 1., 1.])
        for actor, command in ((np.zeros(25), [0., 1., 0.]), (np.r_[np.zeros(25), np.nan], [0., 1., 0.]),
                (np.zeros(26), [0., np.nan, 0.])):
            with self.assertRaises(ValueError):
                p.decode_rates(actor, command, 1., "unload")

    def test_current_GPU_task_class_does_not_override_frozen_V2_physical_control(self):
        tree = ast.parse((ROOT/"src/boulder_v1/gpu_bilateral_shift_env.py").read_text())
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "GpuBilateralShiftEnv")
        methods = {node.name for node in cls.body if isinstance(node, ast.FunctionDef)}
        self.assertFalse(methods & {"_source_startup", "_feedforward", "_filtered_prior", "_make_state", "motor_control", "_foot_tracking"})
        attributes = {target.id for node in cls.body if isinstance(node, ast.Assign)
            for target in node.targets if isinstance(target, ast.Name)}
        self.assertFalse(attributes & {"orientation_damping", "prior_filter_tau_s"})

    def test_native_task_prefix_cold_END_world_suffix_and_both_tasks_feet(self):
        for foot in p.legacy.LIMBS[2:]:
            for goal in ("redistribution", "unload"):
                args = self.fixture(foot, goal)
                before = deepcopy(args)
                result = p.native_observation(*args)
                s = args[-1]
                sign = 1. if foot == "LEFT_FOOT" else -1.
                self.assertEqual(result.shape, (671,))
                self.assertEqual(result.dtype, np.float32)
                raw = np.r_[result[:36], p.legacy.native_observation(*args)]
                names = tuple(args[0].joint(i).name for i in range(25))
                expected = self.symmetry.canonicalize_observation(raw, p.observation_layout(), names, p.legacy.LIMBS[2:].index(foot))
                np.testing.assert_array_equal(result, expected)
                if foot == "RIGHT_FOOT":
                    np.testing.assert_array_equal(result.view(np.uint32), raw.view(np.uint32))
                moving = p.observation_layout()["moving"]
                np.testing.assert_array_equal(result[slice(*moving)], [0., 0., 0., 1.])
                np.testing.assert_allclose(result[:4], [80/800, 1., 35/800, (23 if foot == "LEFT_FOOT" else 27)/800])
                self.assertAlmostEqual(result[10], sign*s["commands"][0]/.1, places=6)
                self.assertAlmostEqual(result[20], sign*s["raw_action"][0], places=6)
                target = 0 if foot == "LEFT_FOOT" else 1
                relative = (s["cold_foot_positions"][[target, 1-target]]-args[1].qpos[:3])/.5
                relative[:, 0] *= sign
                np.testing.assert_allclose(result[24:30], relative.ravel(), atol=1e-6)
                # Only the policy suffix is reflected; physical commands and
                # measured arrays remain in the caller's original world frame.
                goal_slice = old.blocks()["weight_shift_geometry_goal"]
                np.testing.assert_allclose(result[36:][goal_slice][-4:],
                    [.5, 0., .5, -sign*s["commands"][0]] if goal == "redistribution" else [0., .0002, .5, -sign*s["commands"][0]])
                np.testing.assert_array_equal(args[1].qpos, before[1].qpos)
                np.testing.assert_array_equal(s["raw_action"], before[-1]["raw_action"])

    def test_first_observation_baseline_windows_are_zero_not_preparation_force(self):
        args = self.fixture("RIGHT_FOOT")
        args[-1].update(intervals=0, target_force_initial_N=0., target_force_applied_N=0., target_force_endpoint_N=0.,
            ticks=0, ready_ticks=0, redistribution_ticks=0, unload_ticks=0, three_support_ready=False, allocation_last_tick=-50)
        result = p.native_observation(*args)
        np.testing.assert_array_equal(result[[0, 1, 2, 4, 5, 14, 15, 16, 17, 19]], 0.)
        self.assertGreater(result[3], 0.)
        for field in ("target_force_initial_N", "target_force_applied_N", "target_force_endpoint_N"):
            args[-1][field] = None
            with self.assertRaises(ValueError):
                p.native_observation(*args)
            args[-1][field] = 0.

    def test_mirrored_FK_forces_and_state_have_same_canonical_view_without_physical_writes(self):
        left, right = mirrored_fixtures(self)
        before = deepcopy((left, right))
        physical = []
        canonicalize = self.symmetry.canonicalize_observation
        def observe_raw(obs, *args, **kwargs):
            physical.append(obs.copy())
            return canonicalize(obs, *args, **kwargs)
        with patch.object(self.symmetry, "canonicalize_observation", side_effect=observe_raw):
            canonical_left, canonical_right = p.native_observation(*left), p.native_observation(*right)
        np.testing.assert_allclose(canonical_left, canonical_right, rtol=3e-6, atol=2e-6)
        for result, raw in zip((canonical_left, canonical_right), physical):
            np.testing.assert_array_equal(result[:36].view(np.uint32), raw[:36].view(np.uint32))
            np.testing.assert_array_equal(result[slice(*p.observation_layout()["moving"])], [0., 0., 0., 1.])
        np.testing.assert_array_equal(canonical_right.view(np.uint32), physical[1].view(np.uint32))
        for args, original in zip((left, right), before):
            for name in ("qpos", "qvel", "qfrc_actuator", "xpos", "xmat", "site_xpos", "geom_xpos", "geom_xmat"):
                np.testing.assert_array_equal(getattr(args[1], name), getattr(original[1], name))
            for name in ("reference", "rate", "previous_action", "commands", "raw_action", "cold_foot_positions", "cached_low_Nm", "cached_high_Nm", "cached_feedforward_Nm"):
                np.testing.assert_array_equal(args[-1][name], original[-1][name])
            np.testing.assert_array_equal(args[-2]["external_world_on_actor_N"], original[-2]["external_world_on_actor_N"])

    def test_canonical_RIGHT_view_keeps_LEFT_physical_action_sign_and_zero_recovery(self):
        from scripts import long_stage2_native as native
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
            account = Account(directory, self, "unload")
            args = list(self.fixture("LEFT_FOOT", "unload"))
            account.bank["starts"] = [args[5]]
            account.seal("bank", "gpu_validate", "validate", {"validated-bank.json": account.bank})
            account.export(self)
            policy = native._load_frozen_policy(account.c | dict(operation="native", mode="native_qual", trace_job="export"), account, account.bank)
            args[4] = account.bank
            physical_before = deepcopy(args[-1])
            packet = policy.observation(*args)
            np.testing.assert_array_equal(packet[slice(*p.observation_layout()["moving"])], [0., 0., 0., 1.])
            self.assertEqual(args[-1]["target_foot"], "LEFT_FOOT")
            positive_goal = np.r_[.5, .6, .7, np.zeros(23)]
            self.assertEqual(policy.decode_rates(positive_goal, "LEFT_FOOT", [.02, .6, .004])[0], 1.)
            np.testing.assert_array_equal(policy.decode_rates(np.zeros(26), "LEFT_FOOT", [0., 1., 0.]), 0.)
            np.testing.assert_array_equal(policy.decode_rates(np.zeros(26), "LEFT_FOOT", [.02, .6, .004]), [-1., -1., -1.])
            with self.assertRaises(ValueError):
                policy.decode_rates(positive_goal, "RIGHT_FOOT", [.02, .6, .004])
            for name in ("commands", "raw_action", "reference", "previous_action", "cold_foot_positions"):
                np.testing.assert_array_equal(args[-1][name], physical_before[name])

    def test_Native_wrapper_observes_original_committed_raw_prior_without_replacement(self):
        from scripts import long_stage2_native as native
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
            account = Account(directory, self)
            model, data, scene, profile, _, pose, measurement, state = self.fixture()
            account.bank["starts"] = [pose]
            account.seal("bank", "gpu_validate", "validate", {"validated-bank.json": account.bank})
            account.export(self)
            actor = native._load_frozen_policy(account.c | dict(operation="native", mode="native_qual", trace_job="export"),
                account, account.bank)
            state.update(ticks=0, intervals=0, ready_ticks=0, allocation_last_tick=-50,
                cached_feedforward_Nm=np.full(25, 13.), target_force_initial_N=0., target_force_applied_N=0., target_force_endpoint_N=0.)
            before = deepcopy(state)
            block = old.blocks()["stance_cached_feedforward"]
            first = actor.observation(model, data, scene, profile, account.bank, pose, measurement, state)
            self.assertEqual(first.shape, (671,))
            indices, signs = self.symmetry._reflection_map(p.observation_layout(), tuple(model.joint(i).name for i in range(25)))
            lo, hi = p.observation_layout()["stance_cached_feedforward"]
            raw_prior = (13./model.actuator_gear[:, 0]).astype(np.float32)
            np.testing.assert_array_equal(first[lo:hi], raw_prior[indices[lo:hi]-lo]*signs[lo:hi])
            np.testing.assert_array_equal(state["cached_feedforward_Nm"], before["cached_feedforward_Nm"])
            state.update(ticks=100, intervals=100, ready_ticks=99, allocation_last_tick=50, cached_feedforward_Nm=np.linspace(-2., 3., 25))
            prior = state["cached_feedforward_Nm"].copy()
            packet = actor.observation(model, data, scene, profile, account.bank, pose, measurement, state)
            np.testing.assert_array_equal(packet, p.native_observation(model, data, scene, profile, account.bank, pose, measurement, state))
            np.testing.assert_array_equal(state["cached_feedforward_Nm"], prior)
            np.testing.assert_array_equal(state["cached_low_Nm"], before["cached_low_Nm"])
            np.testing.assert_array_equal(state["cached_high_Nm"], before["cached_high_Nm"])

    def test_export_and_numpy_loading_no_backends_or_parameter_changes(self):
        for goal in ("redistribution", "unload"):
            with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
                account = Account(directory, self, goal)
                result = account.export(self)
                actor = p.load_np(account.output/"portable-policy.npz", result["files"])
                obs = np.linspace(-3., 3., 671, dtype=np.float32)
                before = deepcopy(account.a)
                a = actor(obs)
                self.assertEqual(a.shape, (26,))
                active = 2 if goal == "redistribution" else 3
                np.testing.assert_array_equal(a[active:], 0.)
                np.testing.assert_array_equal(a, actor(obs))
                self.assertGreater(len(account.checks), 3)
                self.assertEqual(account.loads, [account.contracts])
                self.assertEqual(actor.metadata["normalization_abi"], p.OBSERVATION)
                self.assertEqual(actor.metadata["observation_reflection"], p.controller_descriptor(goal)["observation_reflection"])
                for k in before:
                    np.testing.assert_array_equal(account.a[k], before[k])
                with self.assertRaises(ValueError):
                    actor(np.zeros(635))
                with self.assertRaises(ValueError):
                    p.load_np(account.output/"portable-policy.npz", {})
                with (account.output/"portable-policy.npz").open("ab") as stream:
                    stream.write(b"tampered")
                with self.assertRaises(ValueError):
                    p.load_np(account.output/"portable-policy.npz", result["files"])

    def test_resealed_stale_contract_history_and_physics_rejected_before_restore(self):
        for change in ("controller", "old_controller", "v2_stats_abi", "v3_controller", "v4_controller", "v5_observation", "missing_reflection", "reflection_order", "reflection_signs", "ankle_cap", "filter_enabled", "orientation_damping", "orientation", "tangent", "635", "layout", "action", "physical", "scratch", "heldout", "bc", "result", "history", "registry"):
            with self.subTest(change=change), tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
                a = Account(directory, self)
                contracts = a.manifest["contracts"]
                if change == "controller":
                    contracts["environment"]["controller"]["foot_tracking"]["kp_N_m"] = 1.
                elif change == "old_controller":
                    contracts["environment"]["controller"].update(id="boulder_gpu_bilateral_shift_goal_relative_motor_tracking_v1", revision=1)
                elif change == "v2_stats_abi":
                    contracts["environment"]["controller"].update(id="boulder_gpu_bilateral_shift_goal_relative_pose_tracking_v2", revision=2)
                    contracts["observation"]["id"] = "boulder_gpu_bilateral_shift_task_first_observation_v1"
                    contracts["action"]["id"] = "boulder_gpu_bilateral_shift_motor_v1:reference_rates"
                elif change == "v3_controller":
                    contracts["environment"]["controller"].update(id="boulder_gpu_bilateral_absolute_supportward_pose_tracking_v3", revision=3)
                    contracts["environment"]["controller"].pop("motor_prior_filter")
                elif change == "v4_controller":
                    contracts["environment"]["controller"].update(id="boulder_gpu_bilateral_absolute_supportward_pose_tracking_v4", revision=4)
                elif change == "v5_observation":
                    contracts["environment"]["controller"].update(id="boulder_gpu_bilateral_absolute_supportward_pose_tracking_v5", revision=5)
                    contracts["environment"]["controller"].pop("observation_reflection")
                    contracts["observation"]["id"] = "boulder_gpu_bilateral_goal_task_first_observation_v3"
                elif change == "missing_reflection":
                    contracts["environment"]["controller"].pop("observation_reflection")
                elif change == "reflection_order":
                    contracts["environment"]["controller"]["observation_reflection"]["normalization"] = "after_policy_normalization"
                elif change == "reflection_signs":
                    contracts["environment"]["controller"]["observation_reflection"]["axial_minus_Sxyz"] = [-1, 1, 1]
                elif change == "ankle_cap":
                    contracts["environment"]["controller"]["ankle_damping_cap_Nm_s_rad"] = .3
                elif change == "filter_enabled":
                    contracts["environment"]["controller"]["motor_prior_filter"] = dict(enabled=True, tau_s=.1)
                elif change == "orientation_damping":
                    contracts["environment"]["controller"]["foot_tracking"]["orientation_kd_Nm_s_rad"] = .2
                elif change == "orientation":
                    contracts["environment"]["controller"]["foot_tracking"]["orientation_scope"] = "selected_foot"
                elif change == "tangent":
                    contracts["environment"]["controller"]["foot_tracking"]["tangent_force_max_N"] = 21.
                elif change == "635":
                    contracts["observation"]["size"] = 635
                elif change == "layout":
                    contracts["observation"]["layout"]["qpos"] = [0, 32]
                elif change == "action":
                    a.manifest["config"]["active_actions"] = 3
                elif change == "physical":
                    contracts["model_abi"]["physical_parameters"] = dict(p.legacy.BASELINE, strength_scale=2.)
                elif change == "scratch":
                    a.manifest["config"]["mode"] = "bc_initialized"
                elif change == "heldout":
                    a.manifest["curriculum"]["qualified_layouts"][0]["partition"] = "validation"
                elif change == "history":
                    a.manifest["curriculum"]["jobs"] = ["unknown"]
                elif change == "registry":
                    contracts["environment"]["registry_json_sha256"] = "0"*64
                a.seal_training(**({"BC_attempts": 1} if change == "bc" else {"contracts": {}} if change == "result" else {}))
                with self.assertRaises((ValueError, KeyError)):
                    p.export(a.c, a.budget, a.output, a)
                self.assertEqual(a.loads, [])
                self.assertFalse((a.output/"portable-policy.npz").exists())

    def test_portable_metadata_cannot_silently_reuse_V5_or_wrong_normalization_order(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
            account = Account(directory, self)
            result = account.export(self)
            path = account.output/"portable-policy.json"
            original = json.loads(path.read_text())
            path.chmod(0o600)
            for change in ("normalization", "reflection", "controller", "schema"):
                metadata = deepcopy(original)
                if change == "normalization":
                    metadata["normalization_abi"] = "boulder_gpu_bilateral_goal_task_first_observation_v3"
                elif change == "reflection":
                    metadata["observation_reflection"]["normalization"] = "reflect_after_normalizing"
                elif change == "controller":
                    metadata["controller_id"] = "boulder_gpu_bilateral_absolute_supportward_pose_tracking_v5"
                else:
                    metadata["schema"] = "unrecognized_actor_schema"
                path.write_text(json.dumps(metadata))
                pins = dict(result["files"], **{path.name: p._sha(path)})
                with self.subTest(change=change), self.assertRaises(ValueError):
                    p.load_np(path.with_suffix(".npz"), pins)


class JaxParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old.JaxParityTests.setUpClass.__func__(cls)

    def test_671_numpy_matches_actual_infer_both_action_counts_and_stats_branches(self):
        with patch.dict(sys.modules, {"boulder_v1": old.pure_package()}):
            g = old.module("_long_stage2_pure_learning", ROOT/"src/boulder_v1/gpu_learning.py")
            for goal in ("redistribution", "unload"):
                for count in (0., 1., 2., 17.):
                    with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
                        a = Account(directory, self, goal)
                        a.a = weights(count)
                        a.restored = old.learner(a.a)
                        result = a.export(self)
                        infer = p.load_np(a.output/"portable-policy.npz", result["files"])
                        own = old.learner(a.a)
                        own.params = self.jax.tree.map(self.jp.asarray, own.params)
                        own.stats = g.ObsStats(*(self.jp.asarray(a.a[k]) for k in ("stats_count", "stats_mean", "stats_m2")))
                        observations = np.random.default_rng(8).normal(0., 5., (4, 671)).astype(np.float32)
                        observations[0, :3] = [-1e5, 0., 1e5]
                        expected = g.infer(own, self.jp.asarray(observations), config=g.PPOConfig(mode="scratch",
                            active_actions=2 if goal == "redistribution" else 3, actor_mean_bound=2.))
                        np.testing.assert_allclose(infer(observations), np.asarray(expected), rtol=2e-6, atol=3e-7)

    def test_absolute_decode_matches_actual_V3_boundary_without_running_physics(self):
        jp = self.jp
        with patch.dict(sys.modules, {"boulder_v1": old.pure_package()}):
            features = old.module("boulder_v1.bilateral_features", ROOT/"src/boulder_v1/bilateral_features.py")
            namespace = dict(jp=jp, goal_lateral_sign=features.goal_lateral_sign,
                GpuWeightShiftEnv=S(_native=lambda e, state, action: action))
            cls = old.source_class("gpu_bilateral_goal_env_v5.py", "GpuBilateralShiftEnv", {"_native"}, namespace)
            for goal in ("redistribution", "unload"):
                for foot in (0, 1):
                    for reversed_source in (False, True):
                        e = object.__new__(cls)
                        e.nworld, e.task_goal, e.dt, e._goal_ready, e._preparing = 1, goal, .002, True, False
                        e.active_actions = 2 if goal == "redistribution" else 3
                        points = np.array([[[-.2, 0., .3], [.2, 0., .3]]])
                        if reversed_source:
                            points = points[:, ::-1].copy()
                        e.weight_shift_foot_points = jp.asarray(points)
                        sign = float(features.goal_lateral_sign(points[0], foot))
                        for actor in (np.zeros(26), np.r_[.0005, .0004, .0001, np.zeros(23)], np.r_[.4, .6, .7, np.zeros(23)], np.r_[-1., 2., 1.5, np.zeros(23)]):
                            for command in ([0., 1., 0.], [sign*.02, .6, .003 if goal == "unload" else 0.]):
                                actor, command = np.asarray(actor, np.float32), np.asarray(command, np.float32)
                                state = S(moving=jp.array([foot+2]), support_fraction=jp.array([command[1]]),
                                    stance=S(start_index=jp.array([0]), metrics=dict(lateral_command_m=jp.array([command[0]]), clearance_command_m=jp.array([command[2]]))))
                                expected = np.asarray(e._native(state, jp.array(actor)[None]))[0, :3]
                                np.testing.assert_allclose(p.decode_rates(actor, command, sign, goal), expected, rtol=2e-6, atol=3e-7)

    def test_complete_Native_pack_matches_actual_V6_observe_for_mirrored_FK_forces_and_layout(self):
        jp, jax = self.jp, self.jax
        with patch.dict(sys.modules, {"boulder_v1": old.pure_package()}):
            features = old.module("boulder_v1.bilateral_features", ROOT/"src/boulder_v1/bilateral_features.py")
            fixture = PolicyTests()
            fixture.schema = old.module("boulder_v1.schema", ROOT/"src/boulder_v1/schema.py")
            geometry = old.module("boulder_v1.contact_geometry", ROOT/"src/boulder_v1/contact_geometry.py")
            symmetry = old.module("boulder_v1.bilateral_symmetry", ROOT/"src/boulder_v1/bilateral_symmetry.py")
            namespace = dict(jp=jp, jax=jax, task_features=features.task_features,
                canonicalize_observation=symmetry.canonicalize_observation)
            base = old.source_class("gpu_env.py", "GpuClimbingEnv", {"_observe"}, namespace)
            parent = old.source_class("gpu_weight_shift_env.py", "GpuWeightShiftEnv", {"_observe", "_geometry_goal", "_support_parts"}, namespace, (base,))
            v2 = old.source_class("gpu_bilateral_shift_env_v2.py", "GpuBilateralShiftEnv", {"_observe"}, namespace, (parent,))
            FrozenV5 = type("FrozenV5", (v2,), {})  # V5 inherits this exact observation method.
            namespace["FrozenV5"] = FrozenV5
            owner = old.source_class("gpu_bilateral_shift_env.py", "GpuBilateralShiftEnv", {"_observe"}, namespace, (FrozenV5,))
            outputs = []
            for args in mirrored_fixtures(fixture):
                model, data, scene, profile, bank, pose, measurement, s = args
                before = deepcopy((data, measurement, s))
                e = object.__new__(owner)
                e.nworld, e._preparing, e._bilateral_ready, e._canonical_ready = 1, False, True, True
                e.task, e.task_goal, e.target_ratio = "stance", "unload", 0.
                e.holds, e.dt, e.horizon_ticks = p.legacy.HOLDS, .002, 5000
                e.effectors, e.effector_geoms, e.root_body = jp.arange(4), jp.arange(4), 1
                e.hold_sites = jp.array([[4, 5, 6, 7], [4, 5, 6, 7], [4, 9, 6, 11], [4, 9, 6, 11]])
                e.grip_capacity = 850.
                e.quality, e.hold_friction = jp.array([r.grip_quality for r in scene.contact_regions]), jp.array([r.friction for r in scene.contact_regions])
                e.profile = jp.array([v for k, v in profile.to_dict().items() if k not in ("name", "power_scale")])
                e.gear, e.ranges = jp.array(model.actuator_gear[:, 0]), jp.array(model.jnt_range)
                e.upper_mask = jp.array([any(part in model.joint(i).name for part in ("shoulder", "elbow", "wrist")) for i in range(25)])
                e._bank_qpos, e._rest_observation_spec = jp.array([pose["qpos"]]), bank["reward"]
                e._perturb_active = lambda ticks: (ticks >= 1000) & (ticks < 1050)
                anchors, normals, supports, sizes, shapes = [], [], [], [], []
                for region in scene.contact_regions:
                    g = geometry.canonical_geometry(region)
                    hand = region.half_size is None
                    anchors.append(g.hand_frame.position if hand else g.foot_frame.position)
                    normals.append(region.normal)
                    supports.append(region.normal if hand else g.foot_surface_frame.normal)
                    sizes.append([region.radius]*3 if hand else region.half_size)
                    shapes.append([1., 0.] if hand else [0., 1.])
                for name, value in dict(anchors=anchors, normals=normals, support=supports, sizes=sizes, shapes=shapes).items():
                    setattr(e, "weight_shift_region_"+name, jp.array(value))
                e.weight_shift_foot_points = jp.array(s["cold_foot_positions"])[None]
                e._canonical_layout = {name: tuple(bounds) for name, bounds in p.observation_layout().items()}
                e._canonical_motor_names = tuple(model.joint(i).name for i in range(25))
                d = S(**{name: jp.asarray(value)[None] for name, value in vars(data).items()})
                d.xmat, d.geom_xmat = d.xmat.reshape(1, 2, 3, 3), d.geom_xmat.reshape(1, 8, 3, 3)
                metrics = {name: jp.array([value]) for name, value in dict(intervals=s["intervals"], target_force_initial_N=80.,
                    target_force_applied_N=35., target_ratio=0., target_gap_endpoint_m=.0001, three_support_ready_s=.402,
                    redistribution_window_s=.402, unload_window_s=0., three_support_ready=True,
                    lateral_command_m=s["commands"][0], clearance_command_m=s["commands"][2],
                    mapper_valid=True, mapper_valid_fraction=s["mapper_valid_fraction"],
                    controller_low_valid=s["low_valid"], controller_high_valid=s["high_valid"], controller_allocation_last_tick=s["allocation_last_tick"]).items()}
                for name, key in dict(raw_action="raw_action", mapper_target_reference="mapper_target_reference",
                        mapper_virtual_root_position="mapper_virtual_root_position", controller_cached_low_Nm="cached_low_Nm",
                        controller_cached_high_Nm="cached_high_Nm", controller_cached_feedforward_Nm="cached_feedforward_Nm").items():
                    metrics[name] = jp.array(s[key])[None]
                values = {name: jp.array(s[name])[None] for name in ("reference", "rate", "previous_action", "stamina", "source")}
                values.update(obs=jp.zeros((1, 671)), assigned=values["source"], goals=values["source"], moving=jp.array([p.legacy.LIMBS.index(s["target_foot"])]),
                    admitted=jp.ones(1, bool), separated=jp.zeros((1, 4), bool), support_ticks=jp.zeros((1, 4), int),
                    ready_ticks=jp.array([s["ready_ticks"]]), ticks=jp.array([s["ticks"]]), forbidden=jp.zeros((1, 4, 4), bool),
                    release_ticks=jp.zeros((1, 2), int), skill_complete=jp.zeros(1, bool), support_fraction=jp.array([s["commands"][1]]),
                    support_request=jp.array([s["raw_action"][1]]), stance=S(start_index=jp.array([0]), metrics=metrics))
                state = namedtuple("State", values)(**values)
                # Reduce the fake live measurements independently, not from a packed observation.
                force, slip, utilization, patch_values = np.zeros((2, 4), np.float32), np.zeros((2, 4), np.float32), np.zeros((2, 4), np.float32), np.zeros((2, 8), np.float32)
                for f, name in enumerate(p.legacy.LIMBS[2:]):
                    total, weighted = np.float32(0.), np.zeros(7, np.float32)
                    for contact in measurement["feet"][fixture.schema.Limb(name)]["sensor"].contacts:
                        h = p.legacy.HOLDS.index(contact.region_id)
                        if contact.normal_force > 1e-6:
                            slip[f, h] = max(slip[f, h], contact.tangential_speed)
                            utilization[f, h] = max(utilization[f, h], contact.friction_utilization)
                        if contact.admissible:
                            force[f, h] += contact.normal_force
                            local = ((np.asarray(contact.point, np.float32)-data.geom_xpos[f+2].astype(np.float32))
                                @data.geom_xmat[f+2].reshape(3, 3).astype(np.float32))/model.geom_size[f+2].astype(np.float32)
                            if local[2] <= -.8:
                                medial = local[0]*(1. if f == 0 else -1.)
                                weighted += np.float32(contact.normal_force)*np.r_[local, local[1] >= .6, local[1] <= -.6, medial >= .6, medial <= -.6]
                                total += np.float32(contact.normal_force)
                    if total > 0:
                        patch_values[f, :7], patch_values[f, 7] = weighted/total, 1.
                contacts, assembled = np.zeros((4, 4), int), np.zeros(4, int)
                for row in measurement["native_contacts"]:
                    for geom in row["geom_ids"]:
                        if geom < 4:
                            assembled[geom] += 1
                            other = next(g for g in row["geom_ids"] if g != geom)
                            if 4 <= other < 8:
                                contacts[geom, other-4] += 1
                sample = S(foot_force=jp.array(force)[None], foot_slip=jp.array(slip)[None], foot_utilization=jp.array(utilization)[None],
                    foot_patch=jp.array(patch_values)[None], contacts=jp.array(contacts)[None], assembled_contacts=jp.array(assembled)[None],
                    hand_load=jp.array([[measurement["hands"][fixture.schema.Limb(name)]["load_N"] for name in p.legacy.LIMBS[:2]]]),
                    hand_hold=jp.array([s["source"][:2]]), hand_active=jp.ones((1, 2)), hand_rows=jp.full((1, 2), 3),
                    bad_contact=jp.zeros(1, bool), overflow=jp.zeros(1, bool), external_world=jp.array(measurement["external_world_on_actor_N"])[None])
                actual = np.asarray(e._observe(state, d, sample).obs)[0]
                np.testing.assert_allclose(actual, p.native_observation(*args), rtol=3e-6, atol=3e-7)
                np.testing.assert_array_equal(np.asarray(state.moving), [p.legacy.LIMBS.index(s["target_foot"])])
                np.testing.assert_array_equal(data.qpos, before[0].qpos)
                np.testing.assert_array_equal(measurement["external_world_on_actor_N"], before[1]["external_world_on_actor_N"])
                np.testing.assert_array_equal(s["raw_action"], before[2]["raw_action"])
                outputs.append(actual)
            np.testing.assert_allclose(outputs[0], outputs[1], rtol=3e-6, atol=2e-6)


if __name__ == "__main__":
    unittest.main()
