"""Fenced NumPy/fake-only Native contracts. No engine, GPU, compile or account.

PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python tests/test_contact_task_native.py
"""
from contextlib import contextmanager
from copy import deepcopy
import builtins
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as S
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ORIGINAL_IMPORT = builtins.__import__


def fenced_import(name, *args, **kwargs):
    if name.split(".")[0] in ("mujoco", "jax", "warp", "torch", "boulder_v1"):
        raise AssertionError("Physical/public-backend import forbidden: " + name)
    return ORIGINAL_IMPORT(name, *args, **kwargs)


with patch("builtins.__import__", side_effect=fenced_import):
    from scripts import contact_task_native as native
    task_api, layout, posture, edge = native._api()
    runtime = importlib.import_module(task_api.__package__ + ".runtime")
# Load the real sensor data classes and implementation with an inert engine
# placeholder. Neither the public package initializer nor an engine is imported.
with patch("builtins.__import__", side_effect=lambda name, *a, **kw:
        S() if name == "mujoco" else fenced_import(name, *a, **kw)):
    support = importlib.import_module(task_api.__package__ + ".support")
schema = sys.modules[task_api.__package__ + ".schema"]
Limb = schema.Limb


def task_fixture(operation="rest", limb="LEFT_HAND"):
    moving = None if operation == "rest" else limb
    source = {l: l.lower() for l in native.LIMBS}
    desired = {l: h for l, h in source.items() if operation != "release" or l != moving}
    if operation == "transfer":
        desired[moving] = layout.TARGETS[moving]
    return dict(schema="contact_task_v1", id="native_test", operation=operation, moving_limb=moving,
        target_hold=layout.TARGETS[moving] if moving else None, source_contacts=source,
        required_during=[l for l in native.LIMBS if operation not in ("release", "transfer") or l != moving],
        desired_after=desired, desired_force_ratio=.5 if operation == "unload" else 0. if operation == "release" else 1.,
        stable_window_s=.5, target_tolerance_m=.01, target_landing_required=operation == "transfer")


def bank_fixture():
    rows = []
    for hold in layout.HOLD_ORDER:
        hand = "hand" in hold or "reach" in hold
        left = hold.startswith("left") or hold == "foot_target"
        target = hold in layout.TARGET_HOLD_ORDER
        rows.append(dict(id=hold, source_type="HOLD", position=[(-1 if left else 1) * (.2 + .13 * target),
            -.08, (1.4 if hand else .25) + .06 * target], normal=[0., -1., 0.], friction=.9,
            affordances=["GRASP" if hand else "STEP"], radius=.02 if hand else .06,
            half_size=None if hand else [.06, .075, .03], grip_quality=1.))
    document = dict(coordinate_system="world metres", scale=1., walls=[], contact_regions=rows,
        start_configuration={l: l.lower() for l in native.LIMBS}, goal_regions=[], metadata={})
    hinges = np.r_[np.zeros(3), np.tile([1.9, 0., 0., .5, np.pi / 2 - 2.4], 2),
        np.tile([1.1, 0., 0., 1.4, .3 + np.pi / 12, 0.], 2)]
    qpos = np.r_[0., -.5, .9, 1., 0., 0., 0., hinges].tolist()
    xml = "<fake_H8_model_only/>"
    digest = hashlib.sha256(xml.encode()).hexdigest()
    profile = schema.ClimberProfile("baseline").to_dict()
    metadata = dict(scene=document, profile=profile, mjcf_xml=xml, model_xml_sha256=digest,
        profile_sha256=task_api._digest(profile), seed_qpos=qpos, layout_metadata={}, physical_validated=False, native_steps=0)
    pose = dict(id="fake_cold", split="train", family="nominal", qpos=qpos, preload=[0.] * 25,
        stance_feedforward=[0.] * 25, contacts=dict(document["start_configuration"]),
        physical_qualified=False, physical_validated=False)
    rest = task_fixture()
    rest["root_region"] = dict(center_m3=qpos[:3], half_size_m3=[.05, .06, .012])
    return dict(schema="contact_task_bank_v1", fixture=layout.FIXTURE,
        layout=dict(id="movement_anchor", partition="train", geometry_id=layout.geometry_id(document)),
        model_xml_sha256=digest, physical_parameters=profile, fixture_metadata=metadata,
        controller=deepcopy(layout.contract()["controller"]), starts=[pose], tasks=[rest], physical_qualified=False)


def sample_fixture(task=None):
    task = task_fixture() if task is None else task
    ids = [task["source_contacts"][l] for l in native.LIMBS]
    return dict(support_valid=np.ones(4, bool), finite=True, unintended_contacts=[], slip_valid=True,
        loaded_contacts_valid=True,
        active_hold_ids=ids, loads_N=np.array([30., 30., 200., 200.]), resultant_N=np.array([30., 30., 200., 200.]),
        source_gap_m=np.full(4, -.000001), collision_counts=np.array([0, 0, 4, 4]),
        assembled_counts=np.array([0, 0, 4, 4]), hand_active_counts=np.ones(2, int), hand_rows=np.full(2, 3),
        sole_loads_N=np.array([200., 200.]), hold_contact_counts=np.zeros((4, 8), int),
        hold_gaps_m=np.full((4, 8), .1), limb_positions=np.array([[-.2, -.1, 1.4], [.2, -.1, 1.4],
            [-.12, -.1, .3], [.12, -.1, .3]]), target_distance_m=.2, edge={},
        root_position=np.array([0., -.5, .9]), target_reference_feasible=True)


def cleared(sample, moving):
    result = deepcopy(sample)
    result["support_valid"][moving] = False
    result["active_hold_ids"][moving] = None
    for key in ("loads_N", "resultant_N", "collision_counts", "assembled_counts"):
        result[key][moving] = 0
    result["source_gap_m"][moving] = .000201
    if moving < 2:
        result["hand_active_counts"][moving] = result["hand_rows"][moving] = 0
    else:
        result["sole_loads_N"][moving - 2] = 0
    return result


class Budget:
    def __init__(self):
        self.actual = dict(episodes=0, native_intervals=0, policy_decisions=0, optimizer_updates=0, evaluation=0, teacher=0)
        self.job = dict(runtime_cap_s=1800, config=dict(mode="native_qual"),
            quota=dict(episodes=1, native_intervals=30000, policy_decisions=600))
        self.inside, self.entries = False, 0
        self.events = []

    def check(self):
        pass

    def charge(self, key, amount=1):
        if key != "episodes":
            assert self.inside
        assert self.actual[key] + amount <= self.job["quota"][key]
        self.actual[key] += amount
        self.events.append(key)

    @contextmanager
    def native_guard(self):
        assert self.actual["episodes"] == 1 and not self.inside
        self.entries += 1
        self.inside = True
        try:
            yield self
        finally:
            self.inside = False


class Model:
    nq, nv, nu, nbody, njnt = 32, 31, 25, 6, 25

    def __init__(self, bank):
        self.bank = bank
        self.actuator_trnid = np.c_[np.arange(25), np.zeros(25, int)]
        self.jnt_qposadr, self.jnt_dofadr = np.arange(7, 32), np.arange(6, 31)
        self.jnt_range = np.tile([-3., 3.], (25, 1))
        self.jnt_type, self.jnt_limited = np.ones(25, int), np.ones(25, bool)
        self.actuator_gear = np.c_[np.full(25, 100.), np.zeros((25, 5))]
        self.actuator_ctrlrange = np.tile([-1., 1.], (25, 1))
        self.actuator_trntype = self.actuator_dyntype = np.zeros(25, int)
        self.actuator_gaintype = self.actuator_biastype = np.zeros(25, int)
        self.actuator_gainprm = np.ones((25, 10))
        self.actuator_ctrllimited, self.actuator_forcelimited = np.ones(25, bool), np.zeros(25, bool)
        self.body_parentid = np.array([0, 0, 1, 1, 1, 1])
        self.body_rootid = np.array([0, 1, 1, 1, 1, 1])
        self.body_mass = np.array([0., 30.3, 5., 5., 19., 19.])
        self.body_subtreemass = np.array([78.3, 78.3, 5., 5., 19., 19.])
        self.geom_bodyid = np.r_[np.arange(2, 6), np.zeros(8, int)]
        self.site_bodyid = np.array([2, 3, 4, 5])
        self.opt = S(timestep=.002, gravity=np.array([0., 0., -9.81]))
        self.geom_names = [l.lower() + "_geom" for l in native.LIMBS] + ["geom_" + h for h in layout.HOLD_ORDER]

    def joint(self, value):
        i = posture.MOTOR_NAMES.index(value) if isinstance(value, str) else int(value)
        return S(name=posture.MOTOR_NAMES[i], qposadr=[i + 7])

    def body(self, name):
        assert name == "climber_root"
        return S(id=1)

    def geom(self, value):
        i = self.geom_names.index(value) if isinstance(value, str) else int(value)
        return S(id=i, name=self.geom_names[i], bodyid=[self.geom_bodyid[i]],
            size=np.array([.04, .095, .018]) if i < 4 else np.array([.06, .075, .03]))


class Data:
    def __init__(self, model):
        self.model = model
        self.qpos = np.asarray(model.bank["starts"][0]["qpos"], float).copy()
        self.qvel, self.qfrc_actuator, self.qfrc_applied = np.zeros(31), np.zeros(31), np.zeros(31)
        self.xfrc_applied = np.zeros((6, 6))
        self.ctrl = np.zeros(25)
        self.eq_active, self.efc_type, self.efc_id = np.ones(2, bool), np.zeros(6, int), np.repeat([0, 1], 3)
        self.nefc, self.contact, self.time = 6, [], 0.
        self.warning = [S(number=0)]
        self.geom_xpos = np.zeros((12, 3))
        self.geom_xmat = np.tile(np.eye(3).ravel(), (12, 1))
        self.subtree_com = np.tile(self.qpos[:3], (model.nbody, 1))
        self.refresh()

    def refresh(self):
        rotation = posture._root_rotation(self.qpos[3:7], np)
        self.xmat = np.tile(rotation.ravel(), (6, 1))
        self.frames = posture._frames(self.qpos[:3], rotation, self.qpos[7:], np)
        for i in range(4):
            self.geom_xpos[i] = self.site(native.LIMBS[i].lower() + "_site").xpos
        for i, region in enumerate(self.model.bank["fixture_metadata"]["scene"]["contact_regions"]):
            self.geom_xpos[4 + i] = region["position"]

    def site(self, name):
        if name.startswith("site_"):
            foot = name.startswith("site_step_")
            hold = name[len("site_step_") if foot else len("site_"):]
            region = layout._scene(self.model.bank["fixture_metadata"]["scene"]).region(hold)
            geometry = layout.canonical_geometry(region)
            frame = geometry.foot_frame if foot else geometry.hand_frame
            return S(xpos=np.asarray(frame.position))
        i = [l.lower() + "_site" for l in native.LIMBS].index(name)
        position = self.frames[0][i] if i < 2 else self.frames[2][i - 2]
        rotation = np.eye(3) if i < 2 else self.frames[3][i - 2]
        if i < 2:
            rotation = rotation.copy()
            rotation[:, 2] = self.frames[1][i]
        return S(id=i, xpos=position.copy(), xmat=rotation.ravel())

    def geom(self, name):
        i = self.model.geom(name).id
        rotation = self.frames[3][i - 2] if 2 <= i < 4 else np.eye(3)
        return S(xpos=self.geom_xpos[i].copy(), xmat=rotation.ravel())


class Manager:
    def __init__(self, scene):
        self.scene = scene
        self.attachments = {l: S(region=scene.region(h)) for l, h in scene.start_configuration.items() if l.is_hand}
        self.stamina = {l: 1. for l in self.attachments}
        self.calls = []

    def enable_fatigue(self):
        self.calls.append("fatigue_enabled")

    def evaluate_and_update(self, applied_data=None):
        return {l: S(maintain=True) for l in self.attachments}

    def completed_native_step(self, before, *, applied_data):
        assert abs(applied_data.time - before - .002) < 1e-12
        self.calls.append("completed_step")

    def is_attached(self, limb):
        return limb in self.attachments

    def active_attachments(self):
        return self.attachments

    def detach(self, limb):
        self.calls.append(("detach", limb))
        return self.attachments.pop(limb, None) is not None

    def attach(self, limb, region):
        self.calls.append(("attach", limb, region.id))
        self.attachments[limb] = S(region=region)
        return True

    def grip_capacity(self, limb, region):
        return 300. * self.stamina[limb]


class FakeBackend:
    Limb = Limb
    AttachmentStateError = type("FakeAttachmentStateError", (RuntimeError,), {})
    IMPEDANCE_GAINS = dict(waist=(160., 25.), shoulder=(80., 12.), elbow=(60., 6.), wrist=(20., 1.),
        hip=(160., 25.), knee=(120., 12.), ankle=(40., 2.))

    def __init__(self, budget, bank, *, fail_step=None, bad_edge_epoch=None):
        self.budget, self.bank, self.fail_step, self.bad_edge_epoch = budget, bank, fail_step, bad_edge_epoch
        self.model, self.scene = Model(bank), layout._scene(bank["fixture_metadata"]["scene"])
        self.data, self.manager = Data(self.model), Manager(self.scene)
        self.steps, self.controls, self.masks = 0, [], []
        self.mujoco = S(MjData=Data, mj_kinematics=lambda m, d: d.refresh(), mj_step=self.step,
            mjtObj=S(mjOBJ_JOINT=0), mjtJoint=S(mjJNT_HINGE=1, mjJNT_FREE=0),
            mjtTrn=S(mjTRN_JOINT=0), mjtDyn=S(mjDYN_NONE=0), mjtGain=S(mjGAIN_FIXED=0), mjtBias=S(mjBIAS_NONE=0),
            mj_id2name=lambda m, kind, jid: m.joint(jid).name)
        self.canonical_geometry = layout.canonical_geometry

    def make_fixture(self, bank, profile=None):
        assert self.budget.inside and self.budget.actual["episodes"] == 1
        metadata = deepcopy(bank["fixture_metadata"])
        metadata["reconstructed_provenance"] = "not a full-dict-equality identity"
        return self.model, self.data, self.scene, schema.ClimberProfile(**bank["physical_parameters"]), self.data.qpos.copy(), metadata

    make_edge_fixture = make_fixture

    def initialize_static_reference(self, model, data, scene, profile, qpos, intent):
        assert self.budget.inside
        np.testing.assert_array_equal(data.qpos, qpos)
        return S(qpos=tuple(qpos)), self.manager

    def fresh_data(self, model, data):
        assert self.budget.inside
        return deepcopy(data)

    def _static_source_error(self, model, data):
        return "" if np.linalg.norm(data.qvel[:3]) <= .1 else "Actual speed safety exceeded"

    def validate_reference_pose(self, model, qpos):
        if not np.isfinite(qpos).all() or np.any(np.abs(qpos[7:]) > 3.):
            raise ValueError("Actual ROM failure")

    def direct_motor_knot(self, model, qref, vref, action, *, dt):
        assert dt == .002 and np.max(np.abs(action[:25])) <= .25
        return S(q_ref=qref.copy(), qd_ref=vref.copy())

    def compute_pose_control(self, model, data, target_pose=None, kp=None, kd=None, *, target_velocity=None, feedforward=None):
        assert self.budget.inside
        options = dict(kp=kp, kd=kd, target_velocity=target_velocity, feedforward=feedforward)
        self.controls.append(options)
        data.ctrl[:] = [options["feedforward"][n] / 100. for n in posture.MOTOR_NAMES]
        return S(desired_Nm=tuple(data.ctrl * 100.))

    def step(self, model, data):
        assert self.budget.inside
        self.budget.charge("native_intervals")
        self.steps += 1
        data.time += .002
        data.qfrc_actuator[6:] = data.ctrl * 100.

    def measure(self, b, model, data, scene, manager, task, groups):
        assert self.budget.inside
        if self.steps == self.fail_step:
            raise ValueError("Fake applied measurement failure")
        sample = sample_fixture(task)
        sample["limb_positions"] = np.array([data.site(l.lower() + "_site").xpos for l in native.LIMBS])
        sample["external_world_on_actor_N"] = np.c_[np.zeros((4, 2)), sample["loads_N"]]
        if "edge_probe" in self.bank:
            sample["edge"] = dict(static_qualified_sample=not (self.bad_edge_epoch == "endpoint" and data is not self.data),
                sole_load_N=.15 * self.model.body_subtreemass[1] * 9.81,
                dominant_fraction=.7, signed_centroid=.5, yaw_rad=0.)
        return sample

    def allocation(self, b, model, data, scene, manager, sample, active, cold_points):
        assert self.budget.inside
        self.masks.append((self.steps, np.asarray(active).copy()))
        return np.zeros(25), dict(active_mask=np.asarray(active).copy(), estimates_only=True)


class NativeTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("builtins.__import__", side_effect=fenced_import))
        self.enterContext(patch.object(native, "_backend", side_effect=AssertionError("No physical backend")))

    def test_inert_import_and_pure_api_have_no_backend(self):
        # Other suites may legitimately preload sensor bindings or CPU JAX. Test
        # the import boundary in a fresh interpreter, not the parent's registry.
        source = """
import builtins
import importlib
import sys
from unittest.mock import patch

forbidden = {"mujoco", "jax", "jaxlib", "jax_plugins", "warp", "torch", "boulder_v1", "optax", "OpenGL"}
before = set(sys.modules)
assert not any(name.split(".")[0] in forbidden for name in before)
original_import, original_module = builtins.__import__, importlib.import_module
attempts = []

def check(name):
    if name.split(".")[0] in forbidden:
        attempts.append(name)
        raise AssertionError("Backend/public-package import forbidden in clean child: " + name)

def guarded_import(name, *args, **kwargs):
    check(name)
    return original_import(name, *args, **kwargs)

def guarded_module(name, package=None):
    check(importlib.util.resolve_name(name, package) if name.startswith(".") else name)
    return original_module(name, package)

with patch.object(builtins, "__import__", side_effect=guarded_import), \\
        patch.object(importlib, "import_module", side_effect=guarded_module):
    from scripts import contact_task_native as owner
    task, layout, posture, edge = owner._api()
    assert owner.ACTION_SCALE == .25
    assert all(module.__package__ == "_contact_task_native_pure" for module in (task, layout, posture, edge))
    assert not attempts, attempts
    added = set(sys.modules) - before
    assert not any(name.split(".")[0] in forbidden for name in added), added
    assert {name for name in added if name.startswith("scripts.")} == {"scripts.contact_task_native"}
    # Canary attempts prove both fences reject engines without importing them
    # or exposing any model/data constructors.
    for load in (builtins.__import__, importlib.import_module):
        for name in sorted(forbidden):
            try:
                load(name)
            except AssertionError:
                pass
            else:
                raise AssertionError("Child import fence did not reject " + name)
    assert len(attempts) == 2 * len(forbidden), attempts
"""
        result = subprocess.run([sys.executable, "-B", "-c", source], cwd=ROOT,
            env=os.environ | dict(JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
                PYTEST_DISABLE_PLUGIN_AUTOLOAD="1"), capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_all_h8_source_target_ids_and_masks_are_actual_not_metadata(self):
        bank = bank_fixture()
        for i, limb in enumerate(native.LIMBS):
            task = task_fixture("transfer", limb)
            arrays = task_api.task_arrays([task], bank["fixture_metadata"]["scene"], layout.HOLD_ORDER)
            self.assertEqual(arrays["target_ids"][0, i], layout.HOLD_ORDER.index(layout.TARGETS[limb]))
            self.assertEqual(arrays["required_mask"].sum(), 3)
            self.assertFalse(arrays["required_mask"][0, i])
            sample = sample_fixture(task)
            sample["active_hold_ids"][i] = "metadata_claim_not_a_hold"
            state = native.update_evidence(task, dict(released=True), sample, sample, True)
            self.assertFalse(state["landed"])
            other = (i + 1) % 4
            sample["support_valid"][other] = False
            self.assertFalse(native.update_evidence(task, {}, sample, sample, True)["valid"])
            sample["support_valid"][other] = True
            sample["active_hold_ids"][other] = layout.TARGETS[native.LIMBS[other]]
            self.assertFalse(native.update_evidence(task, {}, sample, sample, True)["valid"])

    def test_zero_neutral_commands_bounds_and_hand_foot_independent_grip(self):
        command = np.zeros(9)
        command[7] = 1.
        for limb in native.LIMBS:
            task = task_fixture("transfer", limb)
            np.testing.assert_array_equal(native.integrate_commands(command, np.zeros(9), task), command)
            action = np.ones(9)
            result = native.integrate_commands(command, action, task)
            np.testing.assert_allclose(result[:8], np.clip(command + .002 * native.RATES, native.BOUNDS[:, 0], native.BOUNDS[:, 1])[:8])
            self.assertEqual(result[8], 1. if limb.endswith("HAND") else 0.)
        rest = native.integrate_commands(command, np.ones(9), task_fixture())
        np.testing.assert_array_equal(rest[4:], [0., 0., 0., 1., 0.])
        for action in (np.ones(8), np.full(9, np.nan), np.full(9, 1.001)):
            with self.assertRaises(ValueError):
                native.integrate_commands(command, action, task_fixture())

    def test_force_relief_is_not_detachment_and_both_epochs_are_required(self):
        for i, limb in enumerate(native.LIMBS):
            task = task_fixture("release", limb)
            sample = sample_fixture(task)
            sample["loads_N"][i] = sample["resultant_N"][i] = 0.
            self.assertFalse(native.released(sample, i))
            clear = cleared(sample, i)
            self.assertTrue(native.released(clear, i))
            state = native.update_evidence(task, {}, sample, clear, True)
            self.assertFalse(state["released_now"])
            for key, value in (("source_gap_m", .0002), ("loads_N", 1.001), ("resultant_N", 1.001),
                               ("collision_counts", 1), ("assembled_counts", 1)):
                bad = deepcopy(clear)
                bad[key][i] = value
                self.assertFalse(native.released(bad, i), key)
            if i < 2:
                for key in ("hand_active_counts", "hand_rows"):
                    bad = deepcopy(clear)
                    bad[key][i] = 1
                    self.assertFalse(native.released(bad, i))
            else:
                bad = deepcopy(clear)
                bad["sole_loads_N"][i - 2] = 1.001
                self.assertFalse(native.released(bad, i))

    def test_unload_stays_attached_and_rest_requires_every_support(self):
        for i, limb in enumerate(native.LIMBS):
            task = task_fixture("unload", limb)
            sample = sample_fixture(task)
            sample["loads_N"][i] *= .5
            state = dict(baseline_N=60. if i < 2 else 400.)
            for _ in range(251):
                state = native.update_evidence(task, state, sample, sample, True)
            self.assertTrue(state["task_qualified"])
            self.assertFalse(state["released"])
            self.assertFalse(native.update_evidence(task, state, cleared(sample, i), sample, True)["task_qualified"])
        task, sample = task_fixture(), sample_fixture()
        state = {}
        for _ in range(251):
            state = native.update_evidence(task, state, sample, sample, True)
        self.assertTrue(state["task_qualified"])
        for i in range(4):
            bad = deepcopy(sample)
            bad["support_valid"][i] = False
            self.assertFalse(native.update_evidence(task, state, sample, bad, True)["task_qualified"])

    def test_rest_offset_starts_acquire_declared_root_region_not_just_all_four_support(self):
        task = bank_fixture()["tasks"][0]
        center = np.asarray(task["root_region"]["center_m3"])
        for offset in (.02, .03):
            sample = sample_fixture(task)
            sample["root_position"] = center + [0., 0., offset]
            state = {}
            for _ in range(251):
                state = native.update_evidence(task, state, sample, sample, True)
            self.assertTrue(state["ready"])
            self.assertEqual(state["source_window_s"], .5)
            self.assertEqual(state["task_window_s"], 0.)
            self.assertFalse(state["task_qualified"])
            arrived = deepcopy(sample)
            arrived["root_position"] = center.copy()
            # A single endpoint entering the region cannot start the goal clock.
            self.assertFalse(native.update_evidence(task, state, sample, arrived, True)["task_qualified"])
            for _ in range(251):
                state = native.update_evidence(task, state, arrived, arrived, True)
            self.assertTrue(state["task_qualified"])
            self.assertEqual(state["task_window_s"], .5)
            self.assertFalse(native.update_evidence(task, state, arrived, sample, True)["task_qualified"])

    def test_prepare_unload_release_need_full_future_at_both_epochs_without_blocking_source_clock(self):
        for operation in ("prepare", "unload", "release"):
            for i, limb in enumerate(native.LIMBS):
                task = task_fixture(operation, limb)
                sample = sample_fixture(task)
                baseline = float(sample["loads_N"][i])
                if operation == "unload":
                    sample["loads_N"][i] *= .5
                elif operation == "release":
                    sample = cleared(sample, i)
                state = dict(baseline_N=baseline)
                for _ in range(251):
                    state = native.update_evidence(task, state, sample, sample, True)
                self.assertTrue(state["task_qualified"], (operation, limb))
                for epoch in (0, 1):
                    for missing in (False, True):
                        samples = [deepcopy(sample), deepcopy(sample)]
                        if missing:
                            samples[epoch].pop("target_reference_feasible")
                        else:
                            samples[epoch]["target_reference_feasible"] = False
                        bad = native.update_evidence(task, state, *samples, True)
                        self.assertFalse(bad["task_qualified"])
                        self.assertFalse(bad["target_reference_feasible"])
                        self.assertEqual(bad["task_window_s"], 0.)
                        if operation != "release":
                            self.assertGreater(bad["source_window_s"], .5)

    def test_task_predicate_receives_actual_window_and_both_measured_root_positions(self):
        task = bank_fixture()["tasks"][0]
        applied, end = sample_fixture(task), sample_fixture(task)
        end["root_position"][0] += .001
        with patch.object(task_api, "task_satisfied", wraps=task_api.task_satisfied) as predicate:
            state = native.update_evidence(task, dict(task_ticks=250), applied, end, True)
        self.assertTrue(state["task_qualified"])
        self.assertEqual(predicate.call_count, 2)
        for call, sample in zip(predicate.call_args_list, (applied, end)):
            self.assertEqual(call.kwargs["stable_window_s"], .5)
            self.assertIs(call.kwargs["root_position"], sample["root_position"])
            self.assertIs(call.kwargs["target_reference_feasible"], True)

    def test_numpy_full_endpoint_query_has_no_partial_fraction_fallback(self):
        b = FakeBackend(Budget(), bank_fixture())
        q0 = b.data.qpos.copy()
        hands, normals, feet, shoes = b.data.frames
        rotation = b.data.xmat[1].reshape(3, 3)
        for moving in range(4):
            goal = hands[moving] if moving < 2 else feet[moving - 2]
            normal = normals[moving] if moving < 2 else shoes[moving - 2, :, 2]
            facing = np.eye(3) if moving < 2 else shoes[moving - 2]
            args = (q0[7:], moving, hands, normals, feet, shoes, goal, normal, facing,
                b.model.jnt_range, posture.MOTOR_NAMES)
            valid = posture.contact_task_endpoint(q0[:3], rotation, *args, xp=np)
            self.assertTrue(valid.valid)
            self.assertEqual(valid.valid_fraction, 1.)
            np.testing.assert_array_equal(valid.motor_requests, 0.)
            impossible_root = q0[:3] + [0., 0., 3.]
            failed = posture.contact_task_endpoint(impossible_root, rotation, *args, xp=np)
            self.assertFalse(failed.valid)
            self.assertEqual(failed.valid_fraction, 0.)
            np.testing.assert_array_equal(failed.virtual_root_position, impossible_root)
            np.testing.assert_array_equal(failed.selected_target_position, goal)

    def test_transfer_actual_landing_is_stronger_than_future_or_root_goal_intent(self):
        task = task_fixture("transfer", "LEFT_HAND")
        sample = sample_fixture(task)
        state = dict(released=True, task_ticks=300)
        # A true endpoint query and requested root region cannot stand in for landing.
        self.assertFalse(native.update_evidence(task, state, sample, sample, True)["task_qualified"])
        sample["active_hold_ids"][0] = task["target_hold"]
        sample["target_distance_m"] = .01
        sample["target_reference_feasible"] = False
        self.assertTrue(native.update_evidence(task, state, sample, sample, True)["task_qualified"])
        task["root_region"] = dict(center_m3=[0., -.5, .9], half_size_m3=[.05, .06, .012])
        outside = deepcopy(sample)
        outside["root_position"] += [0., 0., .03]
        self.assertFalse(native.update_evidence(task, state, outside, sample, True)["task_qualified"])

    def test_transfer_actual_target_acquire_load_and_final_stable_window(self):
        for i, limb in enumerate(native.LIMBS):
            task = task_fixture("transfer", limb)
            landing = sample_fixture(task)
            landing["active_hold_ids"][i] = task["target_hold"]
            landing["target_distance_m"] = .01
            state = dict(released=True)
            count = 251 if i < 2 else 1001
            for _ in range(count - 1):
                state = native.update_evidence(task, state, landing, landing, True)
            self.assertFalse(state["task_qualified"])
            state = native.update_evidence(task, state, landing, landing, True)
            self.assertTrue(state["task_qualified"])
            if i >= 2:
                self.assertTrue(state["acquired"])
                self.assertGreaterEqual(state["landing_window_s"], 2.)
            bad = deepcopy(landing)
            bad["target_distance_m"] += .00001
            self.assertFalse(native.update_evidence(task, state, landing, bad, True)["landed"])

    def test_foot_load_acquisition_and_stability_clocks_run_concurrently(self):
        for limb in native.LIMBS[2:]:
            task = task_fixture("transfer", limb)
            i = native.LIMBS.index(limb)
            landing = sample_fixture(task)
            landing["active_hold_ids"][i] = task["target_hold"]
            landing["target_distance_m"] = .01
            state = dict(released=True)
            for count in range(1, 1252):
                state = native.update_evidence(task, state, landing, landing, True)
                if count in (1, 50, 51, 251, 1000, 1001, 1250, 1251):
                    self.assertEqual(state["landing_window_s"], (count - 1) * native.DT)
                    self.assertEqual(state["task_window_s"], (count - 1) * native.DT)
                    self.assertEqual(state["acquired"], count >= 51)
                    self.assertEqual(state["task_qualified"], count >= 1001)
            self.assertEqual(999 * native.DT, 1.998)

    def test_instability_or_root_region_exit_resets_only_stable_window_not_landing(self):
        for interrupt in ("stability", "root_region"):
            task = task_fixture("transfer", "LEFT_FOOT")
            task["root_region"] = dict(center_m3=[0., -.5, .9], half_size_m3=[.05, .06, .012])
            landing = sample_fixture(task)
            landing["active_hold_ids"][2] = task["target_hold"]
            landing["target_distance_m"] = .01
            state = dict(released=True)
            for _ in range(1000):
                state = native.update_evidence(task, state, landing, landing, True)
            disturbed = deepcopy(landing)
            if interrupt == "root_region":
                disturbed["root_position"][2] += .02
            state = native.update_evidence(task, state, disturbed, landing, interrupt != "stability")
            self.assertTrue(state["landed"])
            self.assertEqual(state["landing_window_s"], 2.)
            self.assertEqual(state["task_window_s"], 0.)
            self.assertFalse(state["task_qualified"])
            for _ in range(250):
                state = native.update_evidence(task, state, landing, landing, True)
            self.assertEqual(state["task_window_s"], .498)
            self.assertFalse(state["task_qualified"])
            state = native.update_evidence(task, state, landing, landing, True)
            self.assertEqual(state["task_window_s"], .5)
            self.assertTrue(state["task_qualified"])

    def test_grip_manager_identity_capture_gate_and_no_foot_attachment(self):
        scene = layout._scene(bank_fixture()["fixture_metadata"]["scene"])
        manager = Manager(scene)
        for limb in native.LIMBS[:2]:
            task = task_fixture("transfer", limb)
            self.assertTrue(native.grip_lifecycle(manager, scene, task, -1., False, .1))
            self.assertFalse(native.grip_lifecycle(manager, scene, task, 1., False, 0.))
            self.assertFalse(native.grip_lifecycle(manager, scene, task, 1., True, .001001))
            self.assertTrue(native.grip_lifecycle(manager, scene, task, 1., True, .001))
            self.assertEqual(manager.attachments[Limb(limb)].region.id, task["target_hold"])
        before = list(manager.calls)
        for op in ("rest", "unload", "prepare", "recovery"):
            native.grip_lifecycle(manager, scene, task_fixture(op), -1., True, 0.)
        for limb in native.LIMBS[2:]:
            for grip in (-1., 1.):
                native.grip_lifecycle(manager, scene, task_fixture("transfer", limb), grip, True, 0.)
        self.assertEqual(manager.calls, before)

    def test_forbidden_recontact_is_per_limb_all_eight_hold_slots(self):
        for i in range(4):
            for h in range(8):
                forbidden, sample = np.zeros((4, 8), bool), sample_fixture()
                forbidden[i, h] = True
                sample["hold_contact_counts"][(i + 1) % 4, h] = 1
                self.assertFalse(native.forbidden_recontact(sample, forbidden))
                sample["hold_contact_counts"][i, h] = 1
                self.assertTrue(native.forbidden_recontact(sample, forbidden))
                sample["hold_contact_counts"][i, h] = 0
                sample["hold_gaps_m"][i, h] = 0.
                self.assertTrue(native.forbidden_recontact(sample, forbidden))

    def test_generic_allocation_actual_counts_pressure_points_hand_END_and_disabled_zero(self):
        bank = bank_fixture()
        b = FakeBackend(Budget(), bank)
        sample = sample_fixture()
        sample["current_intent"] = dict(b.scene.start_configuration)
        sample["feet"] = {}
        for i, limb in enumerate((Limb.LEFT_FOOT, Limb.RIGHT_FOOT)):
            # .04m full-width points, weighted 3:1: the measured CoP is .02m.
            xyz = b.data.geom_xpos[2 + i] + np.array([[.04, 0., -.018], [-.04, 0., -.018]])
            sample["feet"][limb] = dict(sensor=S(contacts=[S(point=p, normal_force=f, admissible=True,
                region_id=limb.value.lower()) for p, f in zip(xyz, (150., 50.))]))
        calls = []

        def jac(model, data, position, rotation, point, body):
            position[:, :3] = np.eye(3)
            calls.append((np.asarray(point).copy(), body))

        def jac_com(model, data, position, rotation, body):
            position[:, :3] = np.eye(3)

        allocation_api = __import__(task_api.__package__ + ".support_allocation", fromlist=["allocate_support_forces"])
        b.mujoco.mj_jac, b.mujoco.mj_jacBodyCom = jac, jac_com
        b.allocate_support_forces = allocation_api.allocate_support_forces
        cold = np.zeros((4, 3))
        weight = 78.3 * 9.81
        for selected in (-1, 0, 1, 2, 3):
            active = np.ones(4, bool)
            if selected >= 0:
                active[selected] = False
            torque, plan = native._allocation(b, b.model, b.data, b.scene, b.manager, sample, active, cold)
            np.testing.assert_array_equal(torque, np.zeros(25))
            forces = plan["planned_forces_world_N"]
            ordered = active[list(native.ALLOCATOR_ORDER)]
            np.testing.assert_array_equal(forces[~ordered], 0.)
            np.testing.assert_allclose(forces[:, 2].sum(), weight)
            np.testing.assert_allclose(forces[:2, 2][ordered[:2]], .8 * weight / active[2:].sum())
            np.testing.assert_allclose(forces[2:, 2][ordered[2:]], .2 * weight / active[:2].sum())
            for block, i in enumerate(native.ALLOCATOR_ORDER):
                if not active[i]:
                    np.testing.assert_array_equal(plan["points_world_m"][block], cold[i])
                elif i < 2:
                    np.testing.assert_array_equal(plan["points_world_m"][block], b.data.site(native.LIMBS[i].lower() + "_site").xpos)
                else:
                    np.testing.assert_allclose(plan["points_world_m"][block], b.data.geom_xpos[i] + [.02, 0., -.018])

    def measurement_backend(self, task):
        b = FakeBackend(Budget(), bank_fixture())
        for limb in (Limb.LEFT_FOOT, Limb.RIGHT_FOOT):
            hold = task["target_hold"] if limb.value == task["moving_limb"] else limb.value.lower()
            shoe = b.model.geom(limb.value.lower() + "_geom").id
            b.data.contact.append(S(geom1=b.model.geom("geom_" + hold).id, geom2=shoe,
                efc_address=6 + len(b.data.contact), frame=np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]]),
                pos=b.data.geom_xpos[shoe] + [0., 0., -.018], dist=-1e-6,
                friction=np.array([.9, .9]), normal_force=200., tangential_force=0.))
        b.manager.foot_sensor = support.FootSupportSensor()
        b.manager._constraints = {i: S(limb=limb) for i, limb in enumerate((Limb.LEFT_HAND, Limb.RIGHT_HAND))}
        b.manager._reaction = lambda limb, data: np.array([0., 0., 30.])
        b.manager._capture_measurement = lambda limb, region, data=None, *, kinetic=True: dict(
            penetration_m=0., signed_geom_distance_m=0.)
        b.mujoco.mjtConstraint = S(mjCNSTR_EQUALITY=0)
        b.mujoco.mj_geomDistance = Mock(return_value=.002)
        b.mujoco.mjtObj.mjOBJ_GEOM = 1
        b.mujoco.mj_name2id = lambda model, kind, name: model.geom_names.index(name) if name in model.geom_names else -1
        b.mujoco.mj_jac = lambda model, data, jp, jr, point, body: None

        def contact_force(model, data, index, wrench):
            contact = data.contact[index]
            wrench[:3] = [contact.normal_force, contact.tangential_force, 0.]

        b.mujoco.mj_contactForce = contact_force
        b._unexpected_loaded_contacts = Mock(return_value=[])
        self.enterContext(patch.object(support, "mujoco", b.mujoco))
        groups = {l: {i} for i, l in enumerate(schema.Limb)}
        return b, groups

    def test_real_sensor_and_stage2_measurement_use_stricter_native_cutoff_for_all_feet(self):
        from scripts import stage2_native as base
        task = task_fixture("transfer", "LEFT_FOOT")
        b, groups = self.measurement_backend(task)
        with patch.object(base, "_measure", wraps=base._measure) as measurement:
            sample = native._measure(b, b.model, b.data, b.scene, b.manager, task, groups)
        measurement.assert_called_once()
        for foot in sample["feet"].values():
            self.assertIsInstance(foot["sensor"], support.FootSupportState)
            self.assertTrue(all(isinstance(p, support.FootContact) for p in foot["sensor"].contacts))
        self.assertEqual(sample["hold_contact_counts"].shape, (4, 8))
        self.assertEqual(sample["hold_gaps_m"].shape, (4, 8))
        self.assertEqual(sample["hold_contact_counts"][2, layout.HOLD_ORDER.index(task["target_hold"])], 1)
        self.assertEqual(sample["active_hold_ids"][2], task["target_hold"])
        np.testing.assert_array_equal(sample["hand_rows"], [3, 3])
        np.testing.assert_array_equal(sample["hand_active_counts"], [1, 1])
        self.assertEqual(measurement.call_args.args[5][Limb.LEFT_FOOT], task["target_hold"])
        allowed = b._unexpected_loaded_contacts.call_args.args[2]
        self.assertIn(frozenset(("left_foot_geom", "geom_" + task["target_hold"])), allowed)
        # An allowed target pair is not permission for a wrong-facing/friction
        # contact, including on the selected, unrequired foot. Do not mock out
        # Stage 2: it independently rejects these same >1e-6 N contacts.
        self.assertEqual(native.FORCE_TOLERANCE, support.FORCE_TOLERANCE)
        self.assertEqual(native.FORCE_TOLERANCE, 1e-6)
        for index in (0, 1):
            for force in (0., np.nextafter(1e-6, 0.), 1e-6, np.nextafter(1e-6, np.inf), 5e-5, 1e-4, 200.):
                bad = deepcopy(b.data.contact[index])
                bad.normal_force, bad.frame = force, np.eye(3)
                b.data.contact.append(bad)
                invalid = native._measure(b, b.model, b.data, b.scene, b.manager, task, groups)
                self.assertTrue(invalid["slip_valid"])
                self.assertFalse(invalid["feet"][Limb(native.LIMBS[2 + index])]["sensor"].contacts[-1].admissible)
                self.assertEqual(invalid["support_valid"][2 + index], force <= 1e-6)
                self.assertEqual(invalid["loaded_contacts_valid"], force <= 1e-6)
                self.assertEqual(native.support_valid(invalid, [True, True, False, True]), force <= 1e-6)
                b.data.contact.pop()
        b.data.eq_active[0] = False
        b.data.efc_type = np.ones(6, int)
        detached = native._measure(b, b.model, b.data, b.scene, b.manager, task, groups)
        self.assertEqual(detached["hand_active_counts"][0], 0)
        self.assertEqual(detached["hand_rows"][0], 0)
        self.assertFalse(detached["support_valid"][0])

    def test_real_sensor_friction_tolerance_is_absolute_native_not_gpu(self):
        task = task_fixture("transfer", "LEFT_FOOT")
        b, groups = self.measurement_backend(task)
        contact = b.data.contact[0]
        bound = contact.friction[0] * contact.normal_force
        native_bound = bound + support.FORCE_TOLERANCE
        for tangent in (bound, native_bound, np.nextafter(native_bound, np.inf), bound + 5e-5):
            contact.tangential_force = tangent
            sample = native._measure(b, b.model, b.data, b.scene, b.manager, task, groups)
            point = sample["feet"][Limb.LEFT_FOOT]["sensor"].contacts[0]
            self.assertEqual(point.admissible, tangent <= native_bound)
            self.assertEqual(sample["loaded_contacts_valid"], tangent <= native_bound)
            self.assertEqual(native.support_valid(sample, [True, True, False, True]), tangent <= native_bound)
            self.assertLessEqual(tangent, bound + 1e-4)  # Separate GPU policy, not executed here.

    def config(self, task=None, **changes):
        result = dict(mode="native_qual", operation="native", native_control="zero", controller="task_space",
            fixture=layout.FIXTURE, layout_id="movement_anchor", candidate=0, decisions=60,
            horizon_s=10., task_list=[task if task is not None else bank_fixture()["tasks"][0]])
        result.update(changes)
        return result

    def execute(self, *, config=None, bank=None, fail_step=None, bad_edge_epoch=None, allocation=None, measure=None,
                backend_setup=None, supervisor=None):
        bank = bank_fixture() if bank is None else bank
        budget = Budget()
        b = FakeBackend(budget, bank, fail_step=fail_step, bad_edge_epoch=bad_edge_epoch)
        if backend_setup is not None:
            backend_setup(b)
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as output, \
                patch.object(native, "_backend", return_value=b), \
                patch.object(native, "_load_bank", side_effect=native._load_bank if supervisor is not None else None, return_value=bank), \
                patch.object(native, "_measure", side_effect=measure or b.measure), \
                patch.object(native, "_allocation", side_effect=allocation or b.allocation):
            report = native.run(config or self.config(), budget, output, supervisor if supervisor is not None else object())
            saved = json.loads((Path(output) / "qualification.json").read_text())
            with (Path(output) / "native-samples.jsonl").open() as stream:
                rows = [json.loads(line) for line in stream]
        self.assertEqual(report, saved)
        return S(report=report, rows=rows, budget=budget, backend=b)

    def test_full_fake_episode_charge_guard_prefix_cold_gains_and_no_inference(self):
        result = self.execute(config=self.config(native_control="positive"))
        report, b, budget = result.report, result.backend, result.budget
        self.assertTrue(report["success"])
        self.assertEqual(report["source_preparation_intervals"], 1250)
        self.assertEqual(report["task_intervals"], 5000)
        self.assertEqual(budget.actual["native_intervals"], 6250)
        self.assertEqual(budget.actual["episodes"], budget.entries, 1)
        self.assertEqual(budget.actual["policy_decisions"], 50)
        self.assertEqual(report["inference_label"], "independent_positive_reference")
        self.assertFalse(report["learned_inference"])
        self.assertEqual(report["policy_inference_calls"], 0)
        np.testing.assert_array_equal(b.data.qpos, report["cold_qpos"])
        for options in b.controls:
            self.assertEqual(options["kp"]["left_hip_pitch"], 160.)
            self.assertEqual(options["kd"]["left_ankle_pitch"], 2.)
        self.assertEqual(len(result.rows), 6250)
        self.assertTrue(all(r["integrated"] for r in result.rows))
        self.assertIn("applied", result.rows[-1])
        self.assertIn("endpoint", result.rows[-1])
        self.assertEqual(report["active_support_counts"]["unknown"], 0)
        self.assertEqual(report["actual_counters"], budget.actual)
        self.assertEqual(report["horizon_s"], 10.)
        self.assertEqual(report["actual_task_duration_s"], 10.)
        self.assertEqual(report["controller"]["reference_velocity_scale"], 0)
        policy = report["contact_policy"]
        self.assertEqual(policy["version"], "contact_task_native_strict_v2")
        self.assertEqual(policy["native"]["loaded_foot_force_cutoff_N"], support.FORCE_TOLERANCE)
        self.assertEqual(policy["native"]["friction_tolerance_N"], 1e-6)
        self.assertEqual(policy["native"]["loaded_contact_scope"], "all_feet_including_selected_unrequired")
        self.assertEqual(policy["gpu"], dict(loaded_foot_force_cutoff_N=1e-4, friction_tolerance_N=1e-4))
        self.assertFalse(policy["identical_contact_epsilons"])
        self.assertEqual(policy["matched_success_requires"], "independent_native_and_gpu_success_at_identical_horizons")

    def test_event_prepare_stops_only_after_qualified_checked_applied_and_endpoint_interval(self):
        task = task_fixture("prepare") | dict(context=dict(completion_mode="event", positive_controller="fraction_v1"))
        endpoint = S(valid=True, valid_fraction=1.)
        with patch.object(posture, "contact_task_endpoint", return_value=endpoint):
            result = self.execute(config=self.config(task, horizon_s=12.))
        report = result.report
        self.assertEqual(report["status"], "TASK_SUCCESS")
        self.assertTrue(report["physical_valid"] and report["success"] and report["task_success"])
        self.assertEqual(report["actual_task_duration_s"], .502)
        self.assertEqual(report["task_intervals"], 251)
        self.assertEqual(report["native_intervals"], report["integrated_intervals"])
        self.assertEqual(report["native_intervals"], 1501)
        self.assertEqual(report["actual_counters"]["native_intervals"], 1501)
        self.assertEqual(result.backend.manager.calls.count("completed_step"), 1501)
        self.assertIn("applied", result.rows[-1])
        self.assertIn("endpoint", result.rows[-1])
        self.assertTrue(result.rows[-1]["task_qualified"])

    def test_brake_positive_native_local_latch_and_measured_mapper_dispatch_without_actor(self):
        calls = []
        def mapper(*args, **kwargs):
            calls.append((np.asarray(args[2]).copy(), {k: deepcopy(v) for k, v in kwargs.items() if k != "xp"}))
            return posture.contact_task_requests(*args, reference_tau_s=kwargs["reference_tau_s"],
                action_scale=kwargs["action_scale"], xp=np)
        backend = []
        def setup(b):
            backend.append(b)
        # Readiness is true long enough to latch, then deliberately lost. This
        # is synthetic plumbing evidence, never a Native physical witness.
        def endpoint(*args, **kwargs):
            return S(valid=backend[0].steps < 515, valid_fraction=1.)
        with patch.object(native, "PREPARATION_INTERVALS", 252), \
                patch.object(posture, "contact_task_endpoint", side_effect=endpoint), \
                patch.object(native._brake_api(), "brake_requests", side_effect=mapper):
            result = self.execute(config=self.config(task_fixture("release"), native_control="positive",
                controller="task_space_brake", horizon_s=12.), fail_step=654, backend_setup=setup)
        self.assertTrue(result.report["positive_brake_ready"])
        self.assertFalse(result.report["learned_inference"])
        self.assertEqual(result.report["controller"]["reference_brake_channel"], 9)
        self.assertFalse(result.report["controller"]["writes_root_data"])
        self.assertFalse(result.report["controller"]["injects_reactions"])
        self.assertEqual(calls[0][1]["brake"], 0.)
        self.assertEqual(calls[-1][1]["brake"], 1.)
        np.testing.assert_array_equal(calls[-1][1]["root_position"], result.backend.data.qpos[:3])
        np.testing.assert_array_equal(calls[-1][1]["root_rotation"], result.backend.data.xmat[1].reshape(3, 3))
        task_rows = [r for r in result.rows if r["stage"] == "task"]
        self.assertEqual(len(task_rows[0]["action"]), 10)
        self.assertEqual(task_rows[0]["source_window_s"], 0.)
        self.assertEqual(task_rows[-1]["action"][9], 1.)
        self.assertFalse(result.report["evidence"]["target_reference_feasible"])

    def test_event_qualified_interval_still_fails_manager_limits_and_guard_counter(self):
        task = task_fixture("prepare") | dict(context=dict(completion_mode="event"))
        def setup(b):
            original = b.manager.evaluate_and_update
            def guard(applied_data=None):
                if applied_data is not None and b.steps == 1501:
                    return {Limb.LEFT_HAND: S(maintain=False)}
                return original(applied_data)
            b.manager.evaluate_and_update = guard
        def bad_limits(b):
            original = b._static_source_error
            b._static_source_error = lambda model, data: "Endpoint safety failure" if b.steps == 1501 else original(model, data)
        def bad_counter(b):
            original = b.step
            def step(model, data):
                original(model, data)
                if b.steps == 1501:
                    b.budget.actual["native_intervals"] += 1
            b.mujoco.mj_step = step
        with patch.object(posture, "contact_task_endpoint", return_value=S(valid=True, valid_fraction=1.)):
            for change in (setup, bad_limits, bad_counter):
                with self.subTest(change=change):
                    result = self.execute(config=self.config(task, horizon_s=12.), backend_setup=change)
                    self.assertEqual(result.report["status"], "PHYSICAL_FAILURE")
                    self.assertFalse(result.report["physical_valid"] or result.report["success"])
                    self.assertTrue(result.report["evidence"]["task_qualified"])

    def test_sealed_zero_velocity_scale_controls_real_requested_torque_with_original_gains(self):
        rate = np.linspace(.001, .003, 25)

        def knot(model, q_ref, qd_ref, action, *, dt):
            q_ref, qd_ref = q_ref.copy(), qd_ref.copy()
            q_ref[7:] += rate * dt
            qd_ref[6:] = rate
            return S(q_ref=q_ref, qd_ref=qd_ref)

        def setup(b):
            b.data.qvel[6:] = np.linspace(.01, .03, 25)
            b.direct_motor_knot = knot
            b.compute_pose_control = Mock(wraps=runtime.compute_pose_control)
            self.enterContext(patch.object(runtime, "_import_mujoco", return_value=b.mujoco))

        for control in ("positive", "zero"):
            bank = bank_fixture()
            self.assertEqual(bank["controller"]["reference_velocity_scale"], 0)
            with patch.object(native, "PREPARATION_INTERVALS", 252):
                result = self.execute(config=self.config(native_control=control), bank=bank, fail_step=254, backend_setup=setup)
            self.assertEqual(result.report["controller"]["reference_velocity_scale"], 0)
            self.assertEqual(result.report["native_intervals"], 254)
            scoring = [row for row in result.rows if row["stage"] == "task"]
            self.assertEqual(len(scoring), 2)
            for call in result.backend.compute_pose_control.call_args_list:
                np.testing.assert_array_equal(list(call.kwargs["target_velocity"].values()), np.zeros(25))
            kp = np.array([runtime.IMPEDANCE_GAINS[n.removeprefix("left_").removeprefix("right_").split("_")[0]][0]
                for n in posture.MOTOR_NAMES])
            kd = np.array([runtime.IMPEDANCE_GAINS[n.removeprefix("left_").removeprefix("right_").split("_")[0]][1]
                for n in posture.MOTOR_NAMES])
            for row in scoring:
                np.testing.assert_array_equal(row["reference_rate"], rate)
                expected = (kp * (np.array(row["reference"]) - row["pre_qpos"][7:])
                    - kd * row["pre_qvel"][6:] + row["motor_feedforward_Nm"])
                np.testing.assert_allclose(row["requested_torque_Nm"], expected, atol=1e-14, rtol=0)
                self.assertFalse(np.allclose(row["requested_torque_Nm"], expected + kd * rate))

    def test_selected_foot_inadmissible_non_slipping_contact_physically_fails_at_every_epoch(self):
        for limb in native.LIMBS[2:]:
            task = task_fixture("transfer", limb)
            selected = native.LIMBS.index(limb)
            for epoch in ("PRE", "APPLIED", "END"):
                def measure(b, model, data, scene, manager, active_task, groups):
                    sample = b.measure(b, model, data, scene, manager, active_task, groups)
                    if active_task["moving_limb"] == limb:
                        current = ("PRE" if b.steps == native.PREPARATION_INTERVALS else
                            "APPLIED" if data is b.data else "END")
                        if current == epoch:
                            sample["support_valid"][selected] = False
                            sample["loaded_contacts_valid"] = False
                            self.assertTrue(sample["slip_valid"])
                            self.assertTrue(all(sample["support_valid"][j] for j in range(4) if j != selected))
                    return sample

                # The separate full-prefix test retains the production 1250
                # intervals; this fake needs just enough samples for .5s prep.
                with patch.object(native, "PREPARATION_INTERVALS", 252):
                    result = self.execute(config=self.config(task), measure=measure)
                self.assertEqual(result.report["status"], "PHYSICAL_FAILURE", (limb, epoch))
                self.assertFalse(result.report["physical_valid"])
                self.assertIn("global loaded foot contact", result.report["stop_reason"])
                self.assertEqual(result.report["native_intervals"], 252 if epoch == "PRE" else 253)

    def test_native_20s_horizon_is_explicit_capped_and_not_backend_conformance(self):
        result = self.execute(config=self.config(task_fixture("transfer", "LEFT_FOOT"),
            horizon_s=20., decisions=100), fail_step=3)
        self.assertEqual(result.report["horizon_s"], 20.)
        self.assertEqual(result.report["actual_task_duration_s"], 0.)
        self.assertIn("not_claimed", result.report["backend_conformance"])
        self.assertIn("identical_horizons", result.report["backend_conformance"])
        self.assertEqual(result.budget.actual["episodes"], 1)
        self.assertEqual(result.budget.actual["native_intervals"], 3)
        for quota in (11249, 30001):
            budget = Budget()
            budget.job["quota"]["native_intervals"] = quota
            with self.assertRaisesRegex(ValueError, "interval quota"):
                native.run(self.config(horizon_s=20., decisions=100), budget, "/tmp/opencode", object())
            self.assertEqual(budget.actual["episodes"], 0)

    def test_failed_integrated_interval_is_charged_and_reported_unknown(self):
        result = self.execute(fail_step=3)
        self.assertEqual(result.budget.actual["native_intervals"], 3)
        self.assertEqual(result.report["integrated_intervals"], 3)
        self.assertFalse(result.report["success"])
        self.assertIn("applied measurement", result.report["stop_reason"])
        self.assertEqual(result.report["active_support_counts"]["unknown"], 1)
        self.assertEqual(result.report["quality"]["all"]["intervals"], 3)
        self.assertEqual(result.report["quality"]["unknown"]["intervals"], 1)
        self.assertTrue(result.rows[-1]["integrated"])

    def test_allocation_failure_is_control_failure_not_certificate(self):
        result = self.execute(allocation=Mock(side_effect=ValueError("bounded cache unresolved")))
        self.assertEqual(result.budget.actual["episodes"], 1)
        self.assertEqual(result.budget.actual["native_intervals"], 0)
        self.assertFalse(result.report["success"])
        self.assertIn("not an infeasibility certificate", result.report["stop_reason"])
        self.assertTrue(all(a["plan"]["infeasibility_certified"] is False for a in result.report["allocations"]))

    def test_edge_rest_requires_both_measured_epochs_not_a_pose_or_yaw_label(self):
        bank = bank_fixture()
        bank["edge_probe"] = edge.probe_spec("LEFT_FOOT", "medial", 5)
        config = self.config(operation="edge_native", probe_limb="LF", edge_side="medial", edge_roll_deg=5)
        result = self.execute(config=config, bank=bank, bad_edge_epoch="endpoint")
        self.assertTrue(result.report["physical_valid"])
        self.assertTrue(result.report["evidence"]["task_qualified"])
        self.assertFalse(result.report["edge_qualified"])
        self.assertFalse(result.report["success"])
        self.assertEqual(result.report["edge_window_s"], 0.)
        self.assertEqual(result.report["inference_label"], "zero_reference")
        self.assertEqual(result.budget.actual["native_intervals"], 6250)
        self.assertFalse(any(isinstance(call, tuple) and call[0] == "detach" for call in result.backend.manager.calls))

    def test_closed_loop_and_wrong_protocol_fail_before_bank_backend_or_charge(self):
        for changes in (dict(native_control="closed_loop"), dict(checkpoint="old718"), dict(task_list=[]),
                        dict(task_list=[task_fixture(), task_fixture()]), dict(controller="motor_rates"),
                        dict(mode="pose_opt"), dict(horizon_s=9.), dict(horizon_s=21.), dict(decisions=49),
                        dict(horizon_s=20., decisions=99)):
            budget = Budget()
            with patch.object(native, "_load_bank", return_value=bank_fixture()), \
                    self.assertRaises(ValueError):
                native.run(self.config(**changes), budget, "/tmp/opencode", object())
            self.assertEqual(budget.actual["episodes"], 0)

    def test_closed_loop_636_message_is_explicitly_pre_backend(self):
        with self.assertRaisesRegex(ValueError, "636 adapter"):
            native.run(self.config(native_control="closed_loop"), Budget(), "/tmp/opencode", object())

    def test_closed_loop_actual_calls_current_snapshots_and_no_preparation_actor_work(self):
        from scripts import contact_task_policy as policy
        calls, encodings = [], []
        metadata = dict(source_checkpoint=dict(job="frozen636", checkpoint="checkpoint-72"),
            target_qualification=dict(physical_signature_sha256="current_fake_environment"))

        def infer(obs):
            self.assertEqual(obs.shape, (1, 636))
            calls.append(obs.copy())
            action = np.zeros((1, 26), np.float32)
            action[0, 0] = .0001 * len(calls)
            return action

        infer.metadata = metadata

        def encode(model, data, scene, profile, manager, bank, pose, task, sample, state):
            encodings.append(deepcopy(state))
            # Fake sensor encoding only. Real encoder parity is tested separately.
            obs = np.zeros(636, np.float32)
            obs[:32], obs[32:41], obs[41] = data.qpos, state["commands"], state["ticks"]
            return obs

        with patch.object(policy, "native_policy", return_value=infer), \
                patch.object(policy, "native_observation", side_effect=encode):
            result = self.execute(config=self.config(native_control="closed_loop", horizon_s=12., decisions=60,
                checkpoint_job="frozen636", checkpoint="checkpoint-72", trace_job="sealed_export"))
        report = result.report
        self.assertEqual(report["policy_inference_calls"], 60)
        self.assertEqual(report["policy_preparation_inference_calls"], 0)
        self.assertEqual(report["policy_decisions"], 60)
        self.assertTrue(report["learned_inference"])
        self.assertEqual(report["native_intervals"], 7250)
        self.assertEqual(report["horizon_s"], 12.)
        self.assertEqual(report["policy_period_s"], .2)
        self.assertEqual(report["policy_source"], metadata["source_checkpoint"])
        self.assertIn("not_claimed", report["backend_conformance"])
        self.assertEqual([s["ticks"] for s in encodings], list(range(0, 6000, 100)))
        self.assertTrue(all(r["stage"] == "task" for r in result.rows if "policy_inference" in r))
        snapshots = report["policy_observations"]
        self.assertEqual(len(snapshots), len(calls))
        for snapshot, obs in zip(snapshots, calls):
            np.testing.assert_array_equal(snapshot["observation"], obs[0])
            self.assertTrue(snapshot["finite"])
            self.assertIn("actual_current_physical_PRE", snapshot["label"])
        self.assertFalse(np.array_equal(calls[0], calls[-1]))
        np.testing.assert_array_equal(encodings[0]["previous_action"], np.zeros(26))
        np.testing.assert_array_equal(encodings[0]["plan_valid"], [False, False])
        self.assertTrue(np.all(encodings[1]["plan_valid"]))
        self.assertGreater(np.max(np.abs(encodings[1]["previous_action"])), 0.)

    def test_target_policy_observes_allocation_only_while_motors_keep_sole_correction(self):
        from scripts import contact_task_target_policy as policy
        allocated, correction = np.linspace(1., 2., 25), np.full(25, .75)
        slot = slice(*policy.observation_layout()["feedforward"])

        def setup(b):
            for name in ("qacc", "qfrc_bias", "qfrc_passive", "qfrc_constraint"):
                setattr(b.data, name, np.zeros(31))

        def encode(model, data, scene, profile, manager, bank, pose, task, sample, state):
            obs = np.zeros(636, np.float32)
            obs[slot] = state["feedforward"]/model.actuator_gear[:, 0]
            return obs

        def mapper(initial, reference, *args, **kwargs):
            return S(valid=True, motor_requests=np.zeros(25), target_reference=reference)

        for controller, horizon in (("task_space_target", 12.), ("task_space_reach", 20.)):
            calls = []

            def actor(obs):
                calls.append(obs.copy())
                action = np.zeros((1, 26), np.float32)
                action[0, 7], action[0, 9] = -1., 1.
                return action

            actor.metadata = dict(source_checkpoint={}, target_qualification={})
            with self.subTest(controller=controller), patch.object(native, "PREPARATION_INTERVALS", 252), \
                    patch.object(posture, "contact_task_endpoint", return_value=S(valid=True, valid_fraction=1.)), \
                    patch.object(native._stance_api(), "stance_requests", side_effect=mapper), \
                    patch.object(native._stance_api(), "reach_requests", side_effect=mapper), \
                    patch.object(native, "_stance_diagnostics", return_value={}), \
                    patch.object(native, "_stance_support_torque", return_value=(correction, {})), \
                    patch.object(policy, "native_policy", return_value=actor), \
                    patch.object(policy, "native_observation", side_effect=encode), \
                    patch.object(policy, "observation_state", return_value={}), \
                    patch.object(policy, "advance_observation_state", return_value={}), \
                    patch.object(policy, "_infer", side_effect=AssertionError("No NN execution")):
                result = self.execute(config=self.config(task_fixture("transfer"), native_control="closed_loop",
                    phase="contact_physical", controller=controller, horizon_s=horizon, decisions=100,
                    checkpoint_job="fake", checkpoint="fake", trace_job="fake"), fail_step=354,
                    allocation=lambda *a, **k: (allocated.copy(), {}), backend_setup=setup)
            self.assertEqual(len(calls), 2, result.report["stop_reason"])
            self.assertEqual(result.report["policy_preparation_inference_calls"], 0)
            np.testing.assert_array_equal(calls[0][0, slot], 0.)
            np.testing.assert_allclose(calls[1][0, slot], allocated/100., rtol=0, atol=1e-9)
            for control in result.backend.controls[252:]:
                np.testing.assert_array_equal(list(control["feedforward"].values()), allocated+correction)
            for row in result.rows:
                if row["stage"] == "task":
                    np.testing.assert_array_equal(row["motor_feedforward_Nm"], allocated+correction)
            self.assertFalse(result.report["physical_valid"])

    def test_closed_loop_real_encoder_resets_task_clocks_and_encodes_qualified_phase(self):
        from scripts import contact_task_policy as policy
        calls = []

        def infer(obs):
            self.assertEqual(obs.shape, (1, 636))
            self.assertEqual(obs.dtype, np.float32)
            calls.append(obs[0].copy())
            return np.zeros((1, 26), np.float32)

        infer.metadata = dict(source_checkpoint={}, target_qualification={})

        def measure(b, model, data, scene, manager, task, groups):
            sample = b.measure(b, model, data, scene, manager, task, groups)
            sample["hands"] = {Limb(l): dict(load_N=sample["loads_N"][i]) for i, l in enumerate(native.LIMBS[:2])}
            sample["native_contacts"] = []
            for i, limb in enumerate(native.LIMBS[2:], 2):
                hold = task["source_contacts"][limb]
                rotation = data.geom_xmat[i].reshape(3, 3)
                sample["native_contacts"].append(dict(geom_ids=(model.geom("geom_" + hold).id, i), assembled=True,
                    wrench_contact_frame_on_geom2=np.array([sample["loads_N"][i], 0., 0., 0., 0., 0.]),
                    tangential_speed_m_s=0., friction_coefficient=scene.region(hold).friction,
                    frame_world_from_contact=rotation[:, [2, 0, 1]],
                    point_world_m=data.geom_xpos[i] - rotation[:, 2] * model.geom(i).size[2]))
            return sample

        # Only the actor/admission and physical sensors are fake, not the encoder.
        with patch.object(policy, "native_policy", return_value=infer):
            result = self.execute(config=self.config(native_control="closed_loop", horizon_s=12., decisions=60,
                checkpoint_job="p", checkpoint="c", trace_job="e"), measure=measure)
        report = result.report
        self.assertTrue(report["success"], report["stop_reason"])
        self.assertEqual(report["native_intervals"], 7250)
        self.assertEqual(report["source_preparation_intervals"], 1250)
        self.assertEqual(report["policy_preparation_inference_calls"], 0)
        self.assertEqual(report["policy_inference_calls"], 60)
        self.assertEqual(result.budget.actual["policy_decisions"], 60)
        self.assertEqual(len(calls), 60)
        snapshots = report["policy_observations"]
        self.assertEqual(len(snapshots), 60)
        slots = {name: slice(*bounds) for name, bounds in policy.observation_layout().items()}
        phase_slots = [task_api.FEATURE_INDEX["phase_" + name] for name in task_api.PHASES]
        first = calls[0]
        self.assertTrue(report["source_preparation"]["task_qualified"])
        self.assertGreater(report["source_preparation"]["source_window_s"], .5)
        np.testing.assert_array_equal(first[slots["previous_action"]], np.zeros(26))
        np.testing.assert_array_equal(first[slots["plan_valid"]], [0., 0.])
        np.testing.assert_array_equal(first[slots["rate"]], np.zeros(25))
        np.testing.assert_array_equal(first[slots["commands"]], [0., 0., 0., 0., 0., 0., 0., 1., 0.])
        np.testing.assert_allclose(first[slots["reference"]], report["cold_qpos"][7:], atol=1e-7)
        np.testing.assert_allclose(first[slots["hand_load"]], [30. / 850.] * 2, atol=1e-7)
        foot_force = np.zeros((2, 8))
        for f, limb in enumerate(native.LIMBS[2:]):
            foot_force[f, layout.HOLD_ORDER.index(report["task"]["source_contacts"][limb])] = 200. / 800.
        np.testing.assert_array_equal(first[slots["foot_force"]].reshape(2, 8), foot_force)
        np.testing.assert_array_equal(first[slots["sole_contact_patch"]].reshape(2, 8)[:, 7], [1., 1.])
        for decision, (obs, snapshot) in enumerate(zip(calls, snapshots)):
            with self.subTest(decision=decision):
                ticks = decision * native.DECISION_INTERVALS
                window = max(0, ticks - 1) * native.DT
                phase = "stable" if window >= report["task"]["stable_window_s"] else "prepare"
                self.assertEqual(snapshot["interval_index"], 1250 + ticks)
                self.assertEqual(snapshot["task_interval_index"], ticks)
                np.testing.assert_array_equal(snapshot["observation"], obs)
                np.testing.assert_allclose(obs[slots["age"]], [ticks * native.DT], rtol=0, atol=1e-6)
                np.testing.assert_allclose(obs[slots["readiness"]], [window], rtol=0, atol=1e-6)
                np.testing.assert_allclose(obs[slots["source_task_separation_windows"]], [window, window, 0.],
                    rtol=0, atol=1e-6)
                self.assertEqual(obs[task_api.FEATURE_INDEX["measured_task_window_s"]], np.float32(window))
                np.testing.assert_array_equal(obs[phase_slots], [name == phase for name in task_api.PHASES])
                np.testing.assert_array_equal(obs[slots["phase"]], [0., 0., 0., 0., 0., 1.])
                if decision:
                    np.testing.assert_array_equal(obs[slots["plan_valid"]], [1., 1.])

    def test_closed_loop_invalid_action_is_physical_control_failure_never_zero_fallback(self):
        from scripts import contact_task_policy as policy
        for invalid in (np.full((1, 26), np.nan), np.ones((1, 26)), np.zeros((1, 9))):
            actor = Mock(return_value=invalid)
            actor.metadata = dict(source_checkpoint={}, target_qualification={})
            with patch.object(policy, "native_policy", return_value=actor), \
                    patch.object(policy, "native_observation", return_value=np.ones(636, np.float32)), \
                    patch.object(native, "PREPARATION_INTERVALS", 252):
                result = self.execute(config=self.config(native_control="closed_loop", horizon_s=12., decisions=60,
                    checkpoint_job="p", checkpoint="c", trace_job="e"))
            self.assertEqual(result.report["status"], "PHYSICAL_FAILURE")
            self.assertEqual(result.report["policy_inference_calls"], 1)
            self.assertEqual(result.report["native_intervals"], 252)
            actor.assert_called_once()
            self.assertIn("no zero fallback", result.report["stop_reason"])

    def test_learned_unsupported_foot_and_non12s_fail_before_backend_and_charge(self):
        from scripts import contact_task_policy as policy
        for changes in (dict(task_list=[task_fixture("transfer", "LEFT_FOOT")]), dict(horizon_s=10.)):
            budget = Budget()
            with patch.object(native, "_load_bank", return_value=bank_fixture()), \
                    patch.object(policy, "_prove", side_effect=AssertionError("No unsupported proof work")), \
                    self.assertRaises(ValueError):
                native.run(self.config(**(dict(native_control="closed_loop", horizon_s=12., decisions=60,
                    checkpoint_job="p", checkpoint="c", trace_job="e") | changes)), budget, "/tmp/opencode", object())
            self.assertEqual(budget.actual["episodes"], 0)

    def test_explicit_authorities_load_current_sealed_bank_without_facade_load_api_or_old_supervisor(self):
        from scripts import contact_task_worker as worker
        bank = bank_fixture()
        job = dict(id="sealed", output="/tmp/opencode/sealed", config=dict(mode="pose_opt", operation="author"))
        config = self.config(bank_job="sealed")
        for identity, module in worker.AUTHORITIES.items():
            supervisor = S(authorization_id=identity, worker_module=module,
                rules=dict(authorization_id=identity, worker_module=module))
            # Real Native -> shared load_bank dispatch with the current context.
            # Receipt I/O and pure identity validation are stubbed, not accounts.
            with patch.object(worker, "_producer", return_value=job) as producer, \
                    patch.object(worker, "_read", return_value=bank), \
                    patch.object(worker, "_bank_identity") as identity_check:
                result = self.execute(config=config, bank=bank, supervisor=supervisor, fail_step=1)
            self.assertEqual(result.report["native_intervals"], 1)
            self.assertEqual(result.budget.actual["episodes"], 1)
            identity_check.assert_called_once_with(bank, config)
            self.assertEqual(producer.call_count, 2)
            self.assertTrue(all(call.args[0] is supervisor for call in producer.call_args_list))
            self.assertEqual(supervisor.authorization_id, identity)
            self.assertEqual(supervisor.worker_module, module)

    def test_authority_class_and_rules_must_match_explicit_identity_module_pairs_before_load(self):
        from scripts import contact_task_worker as worker
        pairs = tuple(worker.AUTHORITIES.items())
        invalid = [S(), S(authorization_id=[], worker_module="scripts.contact_task_worker", rules={})]
        for identity, module in pairs:
            rules = dict(authorization_id=identity, worker_module=module)
            for changes in (dict(worker_module="scripts.arbitrary_worker"), dict(rules=None), dict(rules={}),
                    dict(rules=dict(rules, authorization_id="old-supervisor")),
                    dict(rules=dict(rules, worker_module="scripts.arbitrary_worker")),
                    dict(worker_module=next(m for _, m in pairs if m != module))):
                invalid.append(S(**(dict(authorization_id=identity, worker_module=module, rules=rules) | changes)))

        class ArbitrarySupervisor:
            authorization_id = "arbitrary-self-consistent-authority"
            worker_module = "scripts.arbitrary_worker"
            rules = dict(authorization_id=authorization_id, worker_module=worker_module)

        invalid.append(ArbitrarySupervisor())
        with patch.object(worker, "load_bank", side_effect=AssertionError("Invalid authority reached bank loader")) as loader:
            for supervisor in invalid:
                with self.subTest(supervisor=supervisor), self.assertRaisesRegex(ValueError, "current contact-task"):
                    native._load_bank(self.config(bank_job="sealed"), supervisor)
            loader.assert_not_called()

    def test_sealed_bank_pure_identity_failure_is_pre_charge_and_pre_backend(self):
        from scripts import contact_task_worker as worker
        bank, budget = bank_fixture(), Budget()
        job = dict(id="sealed", output="/tmp/opencode/sealed", config=dict(mode="pose_opt", operation="author"))

        def reject(document, config):
            self.assertEqual(budget.actual["episodes"], 0)
            self.assertEqual(document, bank)
            raise ValueError("Pure strict bank identity rejected")

        for authorization, module in worker.AUTHORITIES.items():
            rules = dict(authorization_id=authorization, worker_module=module)
            supervisor = S(**rules, rules=rules)
            with patch.object(worker, "_producer", return_value=job), \
                    patch.object(Path, "read_text", return_value=json.dumps(bank)), \
                    patch.object(worker, "_bank_identity", side_effect=reject) as identity, \
                    self.assertRaisesRegex(ValueError, "Pure strict bank"):
                native.run(self.config(bank_job="sealed"), budget, "/tmp/opencode", supervisor)
            identity.assert_called_once()
            self.assertEqual(budget.actual["episodes"], 0)

    def test_full_endpoint_query_uses_measured_pre_end_SO3_not_mapper_virtual_root(self):
        bank, budget = bank_fixture(), Budget()
        b = FakeBackend(budget, bank, fail_step=1252)
        original_step = b.step
        calls = []

        def step(model, data):
            original_step(model, data)
            if b.steps == 1251:
                data.qpos[:3] += [.001, .002, .003]
                data.qpos[3:7] = [np.cos(.02), np.sin(.02), 0., 0.]
                data.refresh()

        def endpoint(position, rotation, reference, moving, *frames, **options):
            calls.append((np.array(position), np.array(rotation), np.array(reference)))
            self.assertEqual(options, dict(xp=np))
            return S(valid=True, valid_fraction=.5 if len(calls) == 2 else 1.)

        b.mujoco.mj_step = step
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as output, \
                patch.object(native, "_backend", return_value=b), patch.object(native, "_load_bank", return_value=bank), \
                patch.object(native, "_measure", side_effect=b.measure), patch.object(native, "_allocation", side_effect=b.allocation), \
                patch.object(posture, "contact_task_endpoint", side_effect=endpoint):
            report = native.run(self.config(task_fixture("prepare")), budget, output, object())
            with (Path(output) / "native-samples.jsonl").open() as stream:
                row = next(json.loads(line) for line in stream if json.loads(line)["task_interval_index"] == 0)
        self.assertEqual(len(calls), 3)  # PRE/end first interval, PRE failed second.
        np.testing.assert_array_equal(calls[0][0], row["pre_qpos"][:3])
        np.testing.assert_array_equal(calls[1][0], row["endpoint_qpos"][:3])
        np.testing.assert_allclose(calls[1][1], posture._root_rotation(np.array(row["endpoint_qpos"][3:7]), np))
        self.assertFalse(np.array_equal(calls[0][1], calls[1][1]))
        np.testing.assert_array_equal(row["applied"]["root_position"], row["pre_qpos"][:3])
        np.testing.assert_array_equal(row["endpoint"]["root_position"], row["endpoint_qpos"][:3])
        self.assertTrue(row["applied_target_reference_feasible"])
        self.assertFalse(row["endpoint_target_reference_feasible"])
        self.assertFalse(row["task_qualified"])
        self.assertEqual(row["task_window_s"], 0.)
        self.assertEqual(report["native_intervals"], 1252)

    def test_shared_positive_future_gate_and_rest_region_from_required_arrays(self):
        task = task_fixture("transfer")
        bank = bank_fixture()
        arrays = task_api.task_arrays([task], bank["fixture_metadata"]["scene"], layout.HOLD_ORDER)
        command = np.zeros((1, 9))
        command[:, 7] = 1.
        feedback = dict(commands=command, cold_root_position=np.array([[0., -.5, .9]]),
            root_position=np.array([[0., -.5, .9]]), reference_rate_max=np.zeros(1),
            selected_load_N=np.ones(1), selected_load_ratio=np.zeros(1), required_support_valid=np.ones(1, bool),
            stable=np.ones(1, bool), source_window_s=np.ones(1), released=np.zeros(1, bool),
            landed=np.zeros(1, bool), selected_attached=np.ones(1, bool), target_distance=np.ones(1),
            task_window_s=np.zeros(1), moving_limb_points=sample_fixture()["limb_positions"][None])
        self.assertEqual(native._positive_action(arrays, feedback)[0, 8], 0.)
        feedback["target_reference_feasible"] = np.ones(1, bool)
        preload = native._positive_action(arrays, feedback)
        self.assertEqual(preload[0, 8], 0.)
        self.assertGreater(preload[0, 5], 0.)
        self.assertEqual(preload[0, 4], 0.)
        command[0, 5] = .005
        self.assertEqual(native._positive_action(arrays, feedback)[0, 8], -1.)
        rest = bank["tasks"][0]
        arrays = task_api.task_arrays([rest], bank["fixture_metadata"]["scene"], layout.HOLD_ORDER)
        feedback["cold_root_position"][:, 2] += .03
        feedback["root_position"][:, 2] += .03
        self.assertTrue(arrays["root_region_required"][0])
        self.assertLess(native._positive_action(arrays, feedback)[0, 2], 0.)
        arrays["root_region_required"][:] = False
        self.assertEqual(native._positive_action(arrays, feedback)[0, 2], 0.)


if __name__ == "__main__":
    unittest.main()
