"""Fake/pure only: no Native/GPU engine imports or campaign execution.

PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python tests/test_stage2_native.py
"""
from collections import namedtuple
from contextlib import contextmanager
import copy
from dataclasses import dataclass
from enum import Enum
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import sys
from types import MappingProxyType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import stage2_policy as portable, stage2_worker as worker

spec = importlib.util.spec_from_file_location("stage2_native_under_test", ROOT/"scripts/stage2_native.py")
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)
spec = importlib.util.spec_from_file_location("posture_pure_under_test", ROOT/"src/boulder_v1/weight_shift_posture.py")
posture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(posture)
NAMES = posture.MOTOR_NAMES


class Limb(str, Enum):
    LEFT_HAND = "LEFT_HAND"
    RIGHT_HAND = "RIGHT_HAND"
    LEFT_FOOT = "LEFT_FOOT"
    RIGHT_FOOT = "RIGHT_FOOT"

    @property
    def is_foot(self):
        return self.value.endswith("FOOT")

    @property
    def is_hand(self):
        return not self.is_foot


def no_backend_import(name, *args, **kwargs):
    if name.split(".")[0] in ("mujoco", "boulder_v1", "jax", "warp", "torch"):
        raise AssertionError("Physical/backend import forbidden in these tests: "+name)
    return ORIGINAL_IMPORT(name, *args, **kwargs)


ORIGINAL_IMPORT = __import__


class Budget:
    def __init__(self):
        self.counts = dict(episodes=0, policy_decisions=0)
        self.entries = self.exits = 0
        self.inside = False

    def charge(self, name, amount=1):
        if name == "policy_decisions":
            assert self.inside
            assert self.counts[name]+amount <= 50
        self.counts[name] += amount

    @contextmanager
    def native_guard(self):
        assert not self.inside and self.entries == 0
        self.entries += 1
        self.inside = True
        try:
            yield
        finally:
            self.inside = False
            self.exits += 1


class Model:
    nu, nq, nv, nbody = 25, 32, 31, 6

    def __init__(self):
        self.opt = SimpleNamespace(timestep=.002, gravity=np.array([0., 0., -9.81]))
        self.actuator_trnid = np.c_[np.arange(25), np.zeros(25, int)]
        self.jnt_qposadr = np.arange(7, 32)
        self.jnt_dofadr = np.arange(6, 31)
        self.jnt_range = np.tile([-3., 3.], (25, 1))
        self.actuator_gear = np.c_[np.full(25, 100.), np.zeros((25, 5))]
        self.actuator_ctrlrange = np.tile([-1., 1.], (25, 1))
        self.body_parentid = np.array([0, 0, 1, 1, 1, 1])
        self.body_rootid = np.array([0, 1, 1, 1, 1, 1])
        self.body_mass = np.array([0., 20., 5., 5., 10., 10.])
        self.body_subtreemass = np.array([50., 50., 5., 5., 10., 10.])
        self.geom_bodyid = np.array([2, 3, 4, 5, 0, 0, 0, 0, 4, 0])
        self.site_bodyid = np.array([2, 3, 4, 5])
        self.geom_names = [n.lower()+"_geom" for n in native.LIMBS]
        self.geom_names += ["geom_"+n for n in ("lh", "rh", "lf", "rf")]+["left_toe_visual", "wall"]

    def geom(self, key):
        i = self.geom_names.index(key) if isinstance(key, str) else int(key)
        return SimpleNamespace(id=i, name=self.geom_names[i], bodyid=[self.geom_bodyid[i]], size=np.array([.02, .03, .02]))

    def joint(self, index):
        return SimpleNamespace(name=NAMES[index])

    def body(self, name):
        assert name == "climber_root"
        return SimpleNamespace(id=1)


class Data:
    def __init__(self, model):
        self.qpos = np.r_[0., 0., 1., 1., 0., 0., 0., np.zeros(25)]
        self.qvel = np.zeros(31)
        self.ctrl = np.zeros(25)
        self.eq_active = np.ones(2, bool)
        self.qfrc_actuator = np.zeros(31)
        self.qfrc_applied = np.zeros(31)
        self.xfrc_applied = np.zeros((6, 6))
        self.time = 0.
        self.warning = [SimpleNamespace(number=0)]
        self.contact = []
        self.geom_xpos = np.zeros((10, 3))
        self.geom_xpos[:4, 2] = .06
        self.geom_xmat = np.tile(np.eye(3).reshape(9), (10, 1))
        self.xpos = np.tile([0., 0., 1.], (6, 1))
        self.xmat = np.tile(np.eye(3).reshape(9), (6, 1))

    def site(self, name):
        i = [n.lower()+"_site" for n in native.LIMBS].index(name)
        return SimpleNamespace(id=i, xpos=np.array([float(i), 0., 1.])+self.qpos[:3], xmat=np.eye(3).reshape(9))

    def geom(self, name):
        i = [n.lower()+"_geom" for n in native.LIMBS].index(name)
        return SimpleNamespace(xpos=self.geom_xpos[i], xmat=self.geom_xmat[i])


class Manager:
    def __init__(self, model, data, scene, budget):
        self.model, self.data, self.scene, self.budget = model, data, scene, budget
        self._fatigue_step_count = 0
        self.stamina = {Limb.LEFT_HAND: 1., Limb.RIGHT_HAND: 1.}
        self.releases = []
        self.calls = []
        self.attachments = {l: SimpleNamespace(region=scene.region(scene.start_configuration[l]))
            for l in Limb if l.is_hand}
        self.foot_sensor = SimpleNamespace(measure=lambda *a, **k: {
            l: SimpleNamespace(measurement_valid=True, supporting=True, slipping=False,
                support_regions=(scene.start_configuration[l],), normal_force=200., tangential_speed=0.,
                friction_utilization=0., contacts=()) for l in Limb if l.is_foot})
        self.fail_at = None

    def enable_fatigue(self):
        self.calls.append("enable")

    def completed_native_step(self, before, *, applied_data):
        assert self.budget.inside and applied_data is self.data
        assert abs(applied_data.time-before-.002) < 1e-12
        self._fatigue_step_count += 1
        self.calls.append(("fatigue", self._fatigue_step_count))
        self.stamina = {l: s-1e-6 for l, s in self.stamina.items()}

    def evaluate_and_update(self, applied_data=None):
        epoch = "endpoint_release" if applied_data is not None else "pre_release"
        self.calls.append((epoch, self._fatigue_step_count))
        bad = applied_data is not None and self.fail_at == self._fatigue_step_count
        if bad:
            self.releases.append(dict(reason="fake real-manager release"))
            self.attachments.pop(Limb.LEFT_HAND)
            self.data.eq_active[0] = False
        return {Limb.LEFT_HAND: SimpleNamespace(maintain=not bad)}

    def is_attached(self, limb):
        return limb in self.attachments

    def active_attachments(self):
        return self.attachments

    def grip_capacity(self, limb, region):
        return 300.*self.stamina[limb]

    def _reaction(self, limb, data):
        return (0., 0., 20.) if limb in self.attachments else (0., 0., 0.)

    def _capture_measurement(self, limb, region, data, *, kinetic):
        return dict(penetration_m=0., signed_geom_distance_m=0.)

    def fatigue_snapshot(self):
        return dict(self.stamina)

    def synchronize_from_live(self):
        self.calls.append("synchronize")


class FakeBackend:
    Limb = Limb
    IMPEDANCE_GAINS = MappingProxyType({
        "waist": (160., 25.), "shoulder": (80., 12.), "elbow": (60., 6.),
        "wrist": (20., 1.), "hip": (160., 25.), "knee": (120., 12.), "ankle": (40., 2.),
    })

    def __init__(self, budget, *, unload=True, partial=False, release_at=None, mapper_invalid_at=None,
                 measurement_failure_at=None, low_allocation_failure=False):
        self.budget, self.unload = budget, unload
        self.partial, self.measurement_failure_at = partial, measurement_failure_at
        self.low_allocation_failure = low_allocation_failure
        self.release_at, self.mapper_invalid_at = release_at, mapper_invalid_at
        self.model = Model()
        self.data = Data(self.model)
        self.scene = SimpleNamespace(start_configuration=dict(zip(Limb, ("lh", "rh", "lf", "rf"))),
            region=lambda h: SimpleNamespace(id=h, friction=1.2))
        self.manager = Manager(self.model, self.data, self.scene, budget)
        self.manager.fail_at = release_at
        self.initializations = self.steps = 0
        self.mapper_calls, self.knots, self.allocation_calls = [], [], []
        self.control_calls = []
        self.mujoco = SimpleNamespace(MjData=Data, mj_kinematics=lambda m, d: None, mj_step=self.step,
            mj_jac=lambda m, d, jac, *args: jac.fill(0.),
            mj_contactForce=lambda m, d, i, w: w.__setitem__(slice(None), d.contact[i].wrench))
        self.canonical_geometry = lambda r: SimpleNamespace(foot_surface_frame=SimpleNamespace(rotation=np.eye(3)))
        self._unexpected_loaded_contacts = lambda *a: ()

    def make_fixture(self, bank, profile=None):
        assert self.budget.counts["episodes"] == 1
        return self.model, self.data, self.scene, object(), self.data.qpos.copy(), dict(mjcf_xml="<fake-only/>")

    def initialize_static_reference(self, m, d, s, p, q, intent):
        assert self.budget.inside
        self.initializations += 1
        d.qpos[:] = q
        return SimpleNamespace(qpos=tuple(q)), self.manager

    def fresh_data(self, m, d):
        assert self.budget.inside
        return copy.deepcopy(d)

    def _static_source_error(self, model, data):
        return "" if np.max(np.abs(data.qvel)) <= 1. else "Whole-source speed safety exceeded"

    def validate_reference_pose(self, model, q):
        if not np.isfinite(q).all() or np.any(np.abs(q[7:]) > 3.):
            raise ValueError("compiled ROM")

    def weight_shift_requests(self, q0, reference, lateral, clearance, foot, hands, normals, feet, shoes, ranges, names, **kwargs):
        assert kwargs == dict(reference_tau_s=1.5, action_scale=.25, xp=np)
        self.mapper_calls.append((q0.copy(), lateral, clearance, foot))
        result = namedtuple("Mapper", "motor_requests target_reference virtual_root_position valid valid_fraction")
        virtual = q0[:3].copy()
        virtual[0] += lateral
        return result(np.r_[.4, np.zeros(24)], reference.copy(), virtual,
            np.asarray(self.steps != self.mapper_invalid_at), np.asarray(1.))

    def direct_motor_knot(self, model, q, v, action, *, dt):
        assert dt == .002 and action.shape == (26,) and action[-1] == 0.
        self.knots.append(action.copy())
        return SimpleNamespace(q_ref=q.copy(), qd_ref=v.copy())

    def compute_pose_control(self, model, data, target, *, kp, kd, target_velocity, feedforward):
        assert self.budget.inside
        assert set(kp) == set(kd) == set(NAMES)
        for name in NAMES:
            kind = name.removeprefix("left_").removeprefix("right_").split("_")[0]
            leg = kind in ("hip", "knee", "ankle")
            assert kp[name] == (3. if leg else 1.)*self.IMPEDANCE_GAINS[kind][0]
            assert kd[name] == (math.sqrt(3.) if leg else 1.)*self.IMPEDANCE_GAINS[kind][1]
        self.control_calls.append((self.steps, kp, kd))
        torque = np.array([feedforward[n] for n in NAMES])
        data.ctrl[:] = torque/100.
        control = SimpleControl(torque)
        control.update(stiffness_Nm_rad=[kp[n] for n in NAMES], damping_Nms_rad=[kd[n] for n in NAMES])
        return control

    def step(self, model, data):
        assert self.budget.inside
        self.steps += 1
        data.time = self.steps*.002
        data.qfrc_actuator[6:] = 100.*data.ctrl

    def measure(self, b, model, data, scene, manager, intent, geom_groups, *, velocity=None):
        applied = data is self.data
        if applied and self.steps == self.measurement_failure_at:
            raise ValueError("fake nonfinite interval measurement")
        if applied:
            assert velocity is None, "Applied measurements must use mj_step's endpoint velocity"
            manager.calls.append(("applied_measure", self.steps))
        else:
            manager.calls.append(("copy_measure", self.steps))
        unloaded = self.unload and self.steps >= 2250
        feet = {}
        valid = [True]*4
        for l in (Limb.LEFT_FOOT, Limb.RIGHT_FOOT):
            clear = unloaded and l == Limb(self.target)
            partial = self.partial and self.steps >= 2250 and l == Limb(self.target)
            force = np.array([0., 0., 0. if clear else 50. if partial else 200.])
            feet[l] = dict(source_normal_N=force[2], all_normal_N=force[2], source_force_world_N=force.copy(),
                all_force_world_N=force, resultant_N=float(np.linalg.norm(force)), contacts=0 if clear else 4,
                assembled_contacts=0 if clear else 4, source_contacts=0 if clear else 4, gap_m=.001 if clear else 0.,
                tangential_speed_max_m_s=0.,
                sensor=dict(slipping=False), support_valid=not clear)
            # Namespace before the owner serializes it; the real sensor is a dataclass.
            feet[l]["sensor"] = SimpleFoot()
            if clear:
                valid[native.LIMBS.index(l.value)] = False
        external = np.array([[0., 0., 20.], [0., 0., 20.],
                             feet[Limb.LEFT_FOOT]["all_force_world_N"], feet[Limb.RIGHT_FOOT]["all_force_world_N"]])
        return dict(hands={}, feet=feet, external_world_on_actor_N=external, support_valid=valid,
            unintended_contacts=[], finite=True, native_contacts=[])

    def allocate(self, b, m, d, s, manager, intent, measurement, cold_feet, target, low, *, use_pressure_center=False):
        self.allocation_calls.append((self.steps, low, manager._fatigue_step_count, use_pressure_center))
        if low and self.low_allocation_failure:
            raise ValueError("fake unavailable low endpoint")
        return np.full(25, 2. if low else 4.), dict(fake=True, low=low)


@dataclass
class SimpleFoot:
    slipping: bool = False
    friction_utilization: float = .25


class SimpleControl(dict):
    saturated = (False,)*25

    def __init__(self, torque):
        super().__init__(commanded_Nm=torque.tolist())


class PortableAccount:
    """Synthetic sealed account and real engine-free portable MLP files."""
    def __init__(self, directory, test):
        self.directory, self.jobs, self.get_calls = Path(directory), {}, []
        api = worker._curriculum()
        rules = copy.deepcopy(api.contract())
        regions = [dict(id=name, source_type="HOLD", position=[-.3+.2*i, 0., 1.4 if "hand" in name else .25],
            normal=[0., -1., 0.], affordances=["GRASP" if "hand" in name else "STEP"], radius=.04,
            half_size=None if "hand" in name else [.07, .025, .03], friction=1.2, grip_quality=1.)
            for i, name in enumerate(portable.HOLDS)]
        document = dict(scale=1., walls=[], contact_regions=regions,
            start_configuration=dict(zip(native.LIMBS, ("left_hand", "right_hand", "left_foot", "right_foot"))))
        rules["foundation"]["geometry_id"] = api.geometry_id(document)
        test.enterContext(patch.object(api, "contract", return_value=rules))
        layout = api.layout_candidate(document, "anchor15")
        xml = "<synthetic-policy-bank/>"
        digest = __import__("hashlib").sha256(xml.encode()).hexdigest()
        layout.update(model_sha256=digest, profile_sha256=worker._digest(portable.BASELINE))
        self.bank = dict(schema="stage1_pose_bank_v1", fixture="symmetric_slope15", layout=layout,
            model_xml_sha256=digest, physical_parameters=copy.deepcopy(portable.BASELINE),
            fixture_metadata=dict(mjcf_xml=xml, model_xml_sha256=digest, scene=layout["scene"], profile=copy.deepcopy(portable.BASELINE)),
            controller=dict(action_scale=.25, reference_velocity_scale=0, allocation_period_intervals=50, nominal_feet_fraction=.8),
            starts=[dict(id="sealed-start", qpos=Data(Model()).qpos.tolist(), preload=[2.]*25, stance_feedforward=[4.]*25)],
            stage2_qualification=dict(task_goal="redistribution"), reward=dict(pelvis_goal_z=.75, reach_s=4.))
        registered = [api.layout_candidate(document, r["id"]) for r in rules["candidate_regions"]]
        offset, observation_layout = 0, {}
        for name, size in portable.OBSERVATION_BLOCKS:
            observation_layout[name] = [offset, offset+size]
            offset += size
        controller = dict(id=portable.CONTROLLER, revision=7, task_goal="redistribution", target_ratio=.5,
            active_actions=2, carrier_actions=26, likelihood_channels=[0, 1], clearance_authority=False,
            coordinates=["lateral_pelvis_goal_rate", "target_foot_support_intent_rate"], rate_scales=[.025, .5],
            command_bounds=[[-.1, .1], [0., 1.]], target_foot="per_world_LEFT_FOOT_or_RIGHT_FOOT",
            reference_tau_s=1.5, action_scale=.25, stiffness_scale=3., damping_scale=math.sqrt(3.), gain_scope="legs",
            gain_motor_groups=["hip", "knee", "ankle"],
            geometric_reference="cold_root_lateral_x_goal_bounded_reach_y_cold_z_and_quaternion",
            contact_targets="unchanged_cold_END_points_normals_and_shoe_rotations",
            allocation_points="current_actual_normal_force_weighted_sole_CoP_and_current_hand_sites_selected_absent_cold_anchor",
            allocation_period_intervals=50, writes_physical_root_pose=False, applies_root_wrench=False,
            attaches_feet=False, injects_planned_reactions=False)
        contracts = dict(profile="baseline", model_abi=dict(nq=32, nv=31, nu=25,
            family="stage2_original_physical_layout_family_v1", physical_parameters=portable.BASELINE),
            observation=dict(id=portable.OBSERVATION, size=635, layout=observation_layout),
            action=dict(id=portable.ACTION, size=26, active_actions=2),
            environment=dict(controller=controller, task_goal="redistribution", active_actions=2, original_physical_limits=True,
                family_contract_sha256=worker._digest(rules), source_bank_sha256=rules["foundation"]["source_bank_sha256"],
                registered_regions=rules["candidate_regions"], randomization_half_width=rules["randomization_half_width"],
                all_source_geometry_ids=sorted(l["geometry_id"] for l in registered),
                registered_train_geometry_ids=sorted(l["geometry_id"] for l in registered if l["partition"] == "train"),
                bank_controller=self.bank["controller"], horizon_s=10., inner_period_s=.02, policy_period_s=.2, learning_reward_scale=.02))
        self.manifest = dict(schema="boulder_gpu_learner_v1", dynamics_state_saved=False,
            config=dict(mode="scratch", active_actions=2, actor_mean_bound=2.), contracts=contracts,
            curriculum=dict(stage="weight_shift", task_goal="redistribution", qualified_layouts=[layout],
                trained_geometry_ids=[layout["geometry_id"]]))
        self.checkpoint = "checkpoint-0000000001"
        self.c = dict(operation="native", mode="native_qual", checkpoint_job="train", checkpoint=self.checkpoint,
            trace_job="export", bank_job="bank", fixture="symmetric_slope15", layout_id="anchor15",
            target_foot="LEFT_FOOT", decisions=50, candidate=0)
        self.seal("bank", "gpu_validate", "validate", {"validated-bank.json": self.bank})
        state = b"synthetic checkpoint; never restored or imported"
        self.manifest["state_sha256"] = __import__("hashlib").sha256(state).hexdigest()
        evidence = dict(complete=True, contracts=contracts, BC_attempts=0, teacher_targets=False, imitation=False, task_goal="redistribution")
        self.seal("train", "gpu_train", "train", {self.checkpoint+"/manifest.json": self.manifest,
            self.checkpoint+"/state.npz": state, "result.json": evidence})
        self.frozen = worker._checkpoint(self.c, self)
        evaluation = dict(frozen_checkpoint=self.frozen, task_goal="redistribution")
        self.seal("validation", "gpu_eval", "evaluate", {"evaluation.json": evaluation, "traces.npz": b"fake trace", "model.xml": xml.encode()},
            phase="validation", checkpoint_job="train", checkpoint=self.checkpoint)
        selected = dict(self.frozen, schema="stage2_policy_selection_v1", task_goal="redistribution", active_actions=2,
            training_ended=True, validation_job="validation", validation_sha256=self.jobs["validation"]["details"]["files"]["evaluation.json"])
        (self.directory/"POLICY_SELECTED.json").write_text(json.dumps(selected))
        self.arrays = {name: np.zeros(shape, np.float32) for name, shape in portable.ARRAY_SHAPES.items()}
        self.arrays.update(stats_count=np.asarray(17., np.float32), stats_m2=np.full(635, 17., np.float32),
            actor_mean_bound=np.asarray(2., np.float32))
        self.arrays["hidden0_w"][0, 0] = .6
        self.arrays["hidden1_w"][0, 0] = .7
        self.arrays["actor_w"][0, :2] = [.5, -.4]
        self.arrays["actor_b"][:2] = [-.7, .8]
        export = self.directory/"export"
        export.mkdir()
        with (export/"portable-policy.npz").open("xb") as stream:
            np.savez(stream, **self.arrays)
        metadata = dict(schema=portable.SCHEMA, controller_id=portable.CONTROLLER, frozen_checkpoint=self.frozen,
            config=self.manifest["config"], contracts=contracts, curriculum=self.manifest["curriculum"],
            geometry_id=layout["geometry_id"], actor_mean_bound=2., active_actions=2, deterministic=True,
            stats_adaptation=False, teacher_targets=False, imitation=False, BC_attempts=0,
            arrays={k: list(v) for k, v in portable.ARRAY_SHAPES.items()},
            producer_result_sha256=self.jobs["train"]["details"]["files"]["result.json"],
            portable_policy_sha256=native._sha(export/"portable-policy.npz"))
        (export/"portable-policy.json").write_text(json.dumps(metadata))
        pins = {name: native._sha(export/name) for name in ("portable-policy.npz", "portable-policy.json")}
        result = dict(complete=True, status="FROZEN_ACTOR_EXPORTED", frozen_checkpoint=self.frozen, files=pins,
            optimizer_updates=0, policy_decisions=0, physics_intervals=0)
        self.seal("export", "pose_opt", "export", {"result.json": result},
            **{k: self.c[k] for k in ("checkpoint_job", "checkpoint", "bank_job", "fixture", "layout_id")})
        self.jobs["export"]["details"]["files"].update(pins)

    def get(self, identity):
        self.get_calls.append(identity)
        if identity not in self.jobs:
            raise ValueError("Unknown synthetic producer")
        return copy.deepcopy(self.jobs[identity])

    def seal(self, identity, mode, operation, files, **config):
        directory = self.directory/identity
        directory.mkdir(exist_ok=True)
        for name, value in files.items():
            path = directory/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(value) if isinstance(value, bytes) else path.write_text(json.dumps(value))
        self.jobs[identity] = dict(id=identity, state="succeeded", output=str(directory),
            config=dict(mode=mode, operation=operation, **config),
            details=dict(files={name: native._sha(directory/name) for name in files}))


class PolicyBackend(FakeBackend):
    def make_fixture(self, bank, profile=None):
        assert self.budget.counts["episodes"] == 1
        self.bank = bank
        self.scene = SimpleNamespace(start_configuration={l: l.value.lower() for l in Limb},
            region=lambda h: SimpleNamespace(id=h, friction=1.2),
            to_dict=lambda: copy.deepcopy(bank["fixture_metadata"]["scene"]))
        self.manager = Manager(self.model, self.data, self.scene, self.budget)
        self.manager.fail_at = self.release_at
        return self.model, self.data, self.scene, SimpleNamespace(to_dict=lambda: copy.deepcopy(bank["physical_parameters"])), \
            self.data.qpos.copy(), copy.deepcopy(bank["fixture_metadata"])

    def step(self, model, data):
        super().step(model, data)
        data.qpos[0] += .00001  # Synthetic current physics, never actor command replay.

    def measure(self, *args, **kwargs):
        sample = super().measure(*args, **kwargs)
        sample["hands"] = {l: dict(active=l in self.manager.attachments) for l in Limb if l.is_hand}
        return sample

    def allocate(self, *args, **kwargs):
        torque, plan = super().allocate(*args, **kwargs)
        if not kwargs["use_pressure_center"]:
            torque = np.full(25, 7.)  # Prepared high cache must not leak into the first actor observation.
        return torque, plan


class PortableNativeTests(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(tempfile.TemporaryDirectory(dir="/tmp/opencode"))
        self.account = PortableAccount(self.temp, self)
        self.enterContext(patch("builtins.__import__", no_backend_import))

    def observation(self, model, data, scene, profile, bank, pose, measurement, state):
        self.assertIsNot(data, self.backend.data)
        self.assertEqual(data.time, self.backend.data.time)
        self.assertEqual(len(self.backend.mapper_calls), state["ticks"])
        self.observed.append((data.qpos.copy(), copy.deepcopy(state), measurement["feet"][Limb.LEFT_FOOT]["source_normal_N"]))
        result = np.zeros(635, np.float32)
        offset, blocks = 0, {}
        for name, size in portable.OBSERVATION_BLOCKS:
            blocks[name] = slice(offset, offset+size)
            offset += size
        for name, value in dict(qpos=data.qpos, qvel=data.qvel, reference=state["reference"], rate=state["rate"],
                previous_action=state["previous_action"], stamina=state["stamina"], age=[state["ticks"]*.002],
                readiness=[state["ready_ticks"]*.002], weight_shift_commands=state["commands"],
                weight_shift_raw_action=state["raw_action"], stance_cached_feedforward=state["cached_feedforward_Nm"]/100.).items():
            result[blocks[name]] = np.asarray(value).reshape(-1)
        return result

    def execute(self, *, backend_type=PolicyBackend, observation=None, infer=None, **options):
        output = Path(self.temp)/"native"
        output.mkdir()
        budget = Budget()
        self.backend = backend_type(budget, **options)
        self.backend.target = "LEFT_FOOT"
        self.observed = []
        c = dict(self.account.c, lateral_m=.18, clearance_m=.02, support_fraction=1.)  # Ignored by NN, not clipped goals.
        with patch.object(native, "_backend", return_value=self.backend), \
                patch.object(native, "_measure", side_effect=self.backend.measure), \
                patch.object(native, "_allocation", side_effect=self.backend.allocate), \
                patch.object(portable, "native_observation", side_effect=observation or self.observation), \
                patch.object(native, "positive_control_rates", side_effect=AssertionError("NN must not use comparator gates")):
            if infer is None:
                report = native.run(c, budget, output, self.account, self.account.bank)
            else:
                original = portable.load_portable
                def load(*args):
                    actor = original(*args)
                    fake = lambda obs: infer(obs)
                    fake.metadata = actor.metadata
                    return fake
                with patch.object(portable, "load_portable", side_effect=load):
                    report = native.run(c, budget, output, self.account, self.account.bank)
        return report, budget, output

    def test_selected_export_hash_family_and_stateless_numpy_actor(self):
        frozen = native._load_frozen_policy(self.account.c, self.account, self.account.bank)
        self.assertEqual(frozen.proof["frozen_checkpoint"], self.account.frozen)
        self.assertEqual(frozen.metadata["controller_id"], portable.CONTROLLER)
        observation = np.linspace(-1., 1., 635, dtype=np.float32)
        action = frozen.infer(observation)
        np.testing.assert_array_equal(frozen.infer(observation), action)
        np.testing.assert_array_equal(action[2:], np.zeros(24))
        self.assertTrue({"train", "export", "bank", "validation"} <= set(self.account.get_calls))
        with np.load(Path(self.temp)/"export/portable-policy.npz", allow_pickle=False) as arrays:
            for key, value in self.account.arrays.items():
                np.testing.assert_array_equal(arrays[key], value)

    def test_refuses_missing_export_unselected_stale_and_changed_artifacts_before_episode(self):
        original_jobs = copy.deepcopy(self.account.jobs)
        selected_path = Path(self.temp)/"POLICY_SELECTED.json"
        selected = json.loads(selected_path.read_text())
        cases = ("missing_export", "running_export", "wrong_operation", "wrong_checkpoint", "wrong_bank",
                 "selection_checkpoint", "selection_hash", "unselected", "portable_hash", "state_hash", "model_bank")
        for case in cases:
            with self.subTest(case=case):
                self.account.jobs = copy.deepcopy(original_jobs)
                selected_path.write_text(json.dumps(selected))
                c, bank = dict(self.account.c), copy.deepcopy(self.account.bank)
                if case == "missing_export":
                    c.pop("trace_job")
                elif case == "running_export":
                    self.account.jobs["export"]["state"] = "running"
                elif case == "wrong_operation":
                    self.account.jobs["export"]["config"]["operation"] = "author"
                elif case == "wrong_checkpoint":
                    self.account.jobs["export"]["config"]["checkpoint"] = "other"
                elif case == "wrong_bank":
                    self.account.jobs["export"]["config"]["bank_job"] = "other"
                elif case == "selection_checkpoint":
                    selected_path.write_text(json.dumps(selected | dict(checkpoint="other")))
                elif case == "selection_hash":
                    selected_path.write_text(json.dumps(selected | dict(state_sha256="0"*64)))
                elif case == "unselected":
                    selected_path.unlink()
                elif case == "portable_hash":
                    self.account.jobs["export"]["details"]["files"]["portable-policy.npz"] = "0"*64
                elif case == "state_hash":
                    self.account.jobs["train"]["details"]["files"][self.account.checkpoint+"/state.npz"] = "0"*64
                else:
                    bank["model_xml_sha256"] = "0"*64
                budget = Budget()
                with patch.object(native, "_backend", side_effect=AssertionError("No physical imports before admission")):
                    with self.assertRaises(ValueError):
                        native.run(c, budget, Path(self.temp), self.account, bank)
                self.assertEqual(budget.counts["episodes"], 0)

    def test_current_observation_inference_cache_history_and_no_comparator_override(self):
        before = {f: native._sha(Path(self.temp)/"export"/f) for f in ("portable-policy.npz", "portable-policy.json")}
        report, budget, output = self.execute(unload=False, release_at=1451)
        self.assertTrue(report["complete"])
        self.assertEqual(report["scope"], "frozen_policy_native_closed_loop")
        self.assertTrue(report["closed_loop_policy_inference"])
        self.assertIsNone(report["goal_command"])
        self.assertEqual(report["task_goal"], "redistribution")
        self.assertFalse(report["learned_action_replay"])
        self.assertFalse(report["controller"]["positive_control_feedback_gates_applied"])
        self.assertEqual(report["controller"]["id"], portable.CONTROLLER)
        self.assertEqual(report["native_policy"]["count"], 3)
        self.assertEqual(report["native_policy"]["inference_calls"], 3)
        self.assertFalse(report["native_policy"]["stats_adaptation"])
        self.assertEqual(report["native_policy"]["optimizer_updates"], 0)
        self.assertEqual(budget.counts, dict(episodes=1, policy_decisions=3))
        states = [s for _, s, _ in self.observed]
        self.assertEqual([s["ticks"] for s in states], [0, 100, 200])
        self.assertEqual([s["ready_ticks"] for s in states], [0, 99, 199])
        self.assertEqual([s["allocation_last_tick"] for s in states], [-50, 50, 150])
        self.assertFalse(states[0]["low_valid"])
        self.assertTrue(states[0]["high_valid"])
        np.testing.assert_array_equal(states[0]["source"], [0, 2, 1, 3])
        np.testing.assert_array_equal(states[0]["previous_action"], np.zeros(26))
        np.testing.assert_array_equal(states[0]["rate"], np.zeros(25))
        np.testing.assert_array_equal(states[0]["cached_high_Nm"], np.full(25, 4.))
        np.testing.assert_array_equal(states[0]["cached_feedforward_Nm"], np.full(25, 4.))
        self.assertTrue(np.all(states[0]["stamina"] < 1.))
        np.testing.assert_array_equal(states[1]["previous_action"][:25], np.r_[.4, np.zeros(24)])
        np.testing.assert_array_equal(states[0]["mapper_target_reference"], self.account.bank["starts"][0]["qpos"][7:])
        with np.load(output/"native-policy-decisions.npz", allow_pickle=False) as archive:
            obs, actions = archive["observations"], archive["actor_actions"]
            self.assertEqual(obs.shape, (3, 635))
            self.assertEqual(actions.shape, (3, 26))
            np.testing.assert_array_equal(archive["task_ticks"], [0, 100, 200])
            self.assertFalse(np.array_equal(obs[0], obs[1]))
            loaded = portable.load_portable(Path(self.temp)/"export/portable-policy.npz", before)
            np.testing.assert_array_equal(loaded(obs), actions)
            np.testing.assert_array_equal(states[1]["raw_action"], np.r_[actions[0, :2], 0.])
            self.assertEqual(states[1]["previous_action"][-1], actions[0, 1])
            self.assertGreater(actions[0, 1], 0.)
        self.assertEqual(report["native_policy"]["sha256"], native._sha(output/"native-policy-decisions.npz"))
        with (output/"native-samples.jsonl").open() as stream:
            task = [r for line in stream if (r := json.loads(line))["task_interval_index"] is not None]
        self.assertGreater(task[0]["raw_action"][1], 0.)
        self.assertEqual(task[0]["raw_action"][2], 0.)
        self.assertLess(task[0]["command"][1], 1.)
        self.assertTrue(all(r["command"][2] == 0. for r in task))
        self.assertEqual({f: native._sha(Path(self.temp)/"export"/f) for f in before}, before)

    def test_resealed_stale_metadata_policy_family_and_profile_are_rejected(self):
        directory = Path(self.temp)/"export"
        metadata_path, result_path = directory/"portable-policy.json", directory/"result.json"
        original_metadata = json.loads(metadata_path.read_text())
        original_result = json.loads(result_path.read_text())
        for case in ("controller", "model", "profile", "geometry", "frozen", "stats"):
            with self.subTest(case=case):
                metadata = copy.deepcopy(original_metadata)
                if case == "controller":
                    metadata["contracts"]["environment"]["controller"]["id"] = "old_v6"
                elif case == "model":
                    metadata["contracts"]["model_abi"]["family"] = "wrong_family"
                elif case == "profile":
                    metadata["contracts"]["model_abi"]["physical_parameters"]["strength_scale"] = 2.
                elif case == "geometry":
                    metadata["geometry_id"] = "0"*64
                elif case == "frozen":
                    metadata["frozen_checkpoint"]["state_sha256"] = "0"*64
                else:
                    metadata["stats_adaptation"] = True
                metadata_path.write_text(json.dumps(metadata))
                pins = {name: native._sha(directory/name) for name in ("portable-policy.npz", "portable-policy.json")}
                result_path.write_text(json.dumps(original_result | dict(files=pins)))
                self.account.jobs["export"]["details"]["files"].update(pins | {"result.json": native._sha(result_path)})
                with self.assertRaises(ValueError):
                    native._load_frozen_policy(self.account.c, self.account, self.account.bank)

    def test_missing_or_malformed_native_observation_is_physical_failure_not_positive_fallback(self):
        def missing(*args):
            raise AttributeError("missing actual model subtree_com")
        report, budget, output = self.execute(observation=missing, unload=False)
        self.assertTrue(report["complete"])
        self.assertFalse(report["physical_valid"])
        self.assertFalse(report["closed_loop_policy_inference"])
        self.assertEqual(report["integrated_intervals"], 1250)
        self.assertEqual(report["native_policy"]["count"], 0)
        self.assertIn("subtree_com", report["reason"])
        self.assertEqual(budget.counts, dict(episodes=1, policy_decisions=1))
        with np.load(output/"native-policy-decisions.npz", allow_pickle=False) as archive:
            self.assertEqual(archive["observations"].shape, (0, 635))

    def test_wrong_observation_shape_records_error_without_calling_actor(self):
        report, budget, output = self.execute(observation=lambda *args: np.zeros(634, np.float32), unload=False)
        self.assertFalse(report["physical_valid"])
        self.assertEqual(report["policy_inference_error"]["observation_shape"], [634])
        self.assertEqual(report["native_policy"]["inference_calls"], 0)
        self.assertEqual(report["native_policy"]["count"], 0)
        self.assertEqual(budget.counts, dict(episodes=1, policy_decisions=1))

    def test_nonfinite_actor_is_recorded_without_fallback_or_adaptation(self):
        report, budget, output = self.execute(infer=lambda obs: np.full(26, np.nan, np.float32), unload=False)
        self.assertFalse(report["physical_valid"])
        self.assertEqual(report["native_policy"]["inference_calls"], 1)
        self.assertEqual(report["native_policy"]["count"], 0)
        self.assertEqual(report["policy_inference_error"]["actor_shape"], [26])
        self.assertFalse(report["policy_inference_error"]["positive_control_fallback"])
        self.assertEqual(len(report["policy_inference_error"]["observation"]), 635)
        self.assertEqual(report["integrated_intervals"], 1250)
        self.assertEqual(budget.counts, dict(episodes=1, policy_decisions=1))

    def test_actual_separation_is_observed_and_source_recontact_is_not_hidden(self):
        class RecontactBackend(PolicyBackend):
            def measure(self, *args, **kwargs):
                sample = super().measure(*args, **kwargs)
                if self.steps >= 2251:
                    foot = sample["feet"][Limb.LEFT_FOOT]
                    foot.update(source_contacts=1, contacts=1, assembled_contacts=1, gap_m=0.)
                return sample
        report, budget, output = self.execute(backend_type=RecontactBackend, unload=True)
        self.assertFalse(report["physical_valid"])
        self.assertIn("source-foot recontact", report["reason"])
        state = self.observed[-1][1]
        self.assertEqual(state["ticks"], 1000)
        np.testing.assert_array_equal(state["separated"], [False, False, True, False])
        self.assertTrue(state["forbidden"][2, 1])
        self.assertEqual(np.count_nonzero(state["forbidden"]), 1)
        np.testing.assert_array_equal(state["support_ticks"], np.zeros(4))
        self.assertEqual(self.backend.initializations, 1)

class PureTests(unittest.TestCase):
    def test_import_is_backend_free(self):
        with patch("builtins.__import__", no_backend_import):
            isolated = importlib.util.module_from_spec(native.__spec__)
            native.__spec__.loader.exec_module(isolated)
            np.testing.assert_array_equal(isolated.goal_rates([0., 1., 0.], [.1, 0., .01]), [1., 1., 1.])

    def test_json_handles_real_owner_mapping_and_mapper_scalar_arrays(self):
        values = MappingProxyType({Limb.LEFT_HAND: np.asarray(.8), "bad": np.asarray(np.nan),
            "array": np.array([True, False]), "fatigue": MappingProxyType({Limb.RIGHT_HAND: .9})})
        result = native._json(values)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)),
            dict(LEFT_HAND=.8, bad=None, array=[True, False], fatigue=dict(RIGHT_HAND=.9)))

    def test_rates_and_bounds_match_gpu_interface(self):
        command = np.array([0., 1., 0.])
        goal = np.array([-.037, .125, .0037])
        previous = command.copy()
        for tick in range(5000):
            if tick % 100 == 0:
                action = native.goal_rates(command, goal)
            command = native.integrate_rates(command, action)
            self.assertTrue(np.all(np.abs(command-previous) <= native.DT*native.RATE_SCALES+1e-15))
            self.assertTrue(np.all(command >= native.COMMAND_BOUNDS[:, 0]))
            self.assertTrue(np.all(command <= native.COMMAND_BOUNDS[:, 1]))
            previous = command.copy()
        np.testing.assert_allclose(command, goal, atol=1e-14, rtol=0.)
        for bad in ([.10001, 0., 0.], [0., 0., .01001], [0., -1., 0.], [np.nan, 1., 0.]):
            with self.assertRaises(ValueError):
                native.goal_rates([0., 1., 0.], bad)
        with self.assertRaises(ValueError):
            native.integrate_rates(command, [0., np.inf, 0.])

    def test_positive_clearance_requires_unloaded_stable_measurements_only(self):
        command, goal, stable = np.array([0., .8, .003]), np.array([.02, .1, .006]), np.zeros(31)
        baseline = native.goal_rates(command, goal)
        self.assertGreater(baseline[2], 0.)
        unstable = []
        for index, limit in ((0, .02), (3, .05), (6, .1)):
            velocity = stable.copy()
            velocity[index] = np.nextafter(limit, np.inf)
            unstable.append(velocity)
        for load, velocity, blocked in ((10., stable, False), (np.nextafter(10., np.inf), stable, True),
                                       (200., stable, True), *((0., v, True) for v in unstable)):
            with self.subTest(load=load, velocity=velocity.tolist()):
                action = native.positive_control_rates(command, goal, load, velocity,
                    root_x=.02, cold_root_x=0., reference_velocity=np.zeros(25), target_contacts=0)
                self.assertEqual(action[0], baseline[0])
                self.assertEqual(action[1], baseline[1] if native._stable(velocity) else 0.)
                self.assertEqual(action[2], 0. if blocked else baseline[2])
        np.testing.assert_array_equal(command, [0., .8, .003])
        np.testing.assert_array_equal(goal, [.02, .1, .006])
        np.testing.assert_array_equal(stable, np.zeros(31))

    def test_blocked_gates_preserve_reloading_lowering_and_zero_rates(self):
        command = np.array([.01, .5, .006])
        for support, clearance in ((.75, .002), (.5, .006)):
            goal = np.array([-.02, support, clearance])
            baseline = native.goal_rates(command, goal)
            self.assertLessEqual(baseline[1], 0.)
            self.assertLessEqual(baseline[2], 0.)
            velocity = np.r_[.03, np.zeros(30)]
            np.testing.assert_array_equal(native.positive_control_rates(command, goal, 200., velocity,
                root_x=.4, cold_root_x=-.5, reference_velocity=np.full(25, .04), target_contacts=4), baseline)

    def test_unload_gate_uses_actual_constant_world_goal_and_inclusive_lateral_tolerance(self):
        command, goal = np.array([0., 1., 0.]), np.array([.04, 0., .01])
        cold_root_x, stable, reference = -.04, np.zeros(31), np.zeros(25)
        baseline = native.goal_rates(command, goal)
        # The fixed world-X goal is zero, not the cold X plus current command.
        for root_x, allowed in ((0., True), (-.01, True), (.01, True),
                (-np.nextafter(.01, np.inf), False), (np.nextafter(.01, np.inf), False),
                (cold_root_x+command[0], False)):
            with self.subTest(root_x=root_x):
                action = native.positive_control_rates(command, goal, 200., stable,
                    root_x=root_x, cold_root_x=cold_root_x, reference_velocity=reference, target_contacts=0)
                self.assertEqual(action[0], baseline[0])
                self.assertEqual(action[1], baseline[1] if allowed else 0.)
                self.assertEqual(action[2], 0.)
        np.testing.assert_array_equal(command, [0., 1., 0.])
        np.testing.assert_array_equal(goal, [.04, 0., .01])
        np.testing.assert_array_equal(reference, np.zeros(25))

    def test_reference_settling_gates_unloading_and_lift_but_not_lateral_or_lowering(self):
        command, goal, velocity = np.array([0., 1., 0.]), np.array([.04, 0., .01]), np.zeros(31)
        baseline = native.goal_rates(command, goal)
        for rate, allowed in ((.03, True), (-.03, True),
                (np.nextafter(.03, np.inf), False), (-np.nextafter(.03, np.inf), False)):
            with self.subTest(rate=rate):
                reference = np.zeros(25)
                reference[-1] = rate
                original = reference.copy()
                action = native.positive_control_rates(command, goal, 10., velocity,
                    root_x=.04, cold_root_x=0., reference_velocity=reference, target_contacts=0)
                self.assertEqual(action[0], baseline[0])
                np.testing.assert_array_equal(action[1:], baseline[1:] if allowed else [0., 0.])
                np.testing.assert_array_equal(reference, original)
        # Lift still has no lateral-position condition of its own.
        action = native.positive_control_rates(command, goal, 10., velocity,
            root_x=0., cold_root_x=0., reference_velocity=np.zeros(25), target_contacts=0)
        self.assertEqual(action[1], 0.)
        self.assertEqual(action[2], baseline[2])

    def test_any_selected_contact_caps_positive_clearance_without_relaxing_existing_gates(self):
        command, velocity, reference = np.array([0., 1., 0.]), np.zeros(31), np.zeros(25)
        for clearance in (.01, .0002):
            goal = np.array([.04, 0., clearance])
            baseline = native.goal_rates(command, goal)
            for contacts in (0, 1, 4):
                for force in (0., 5., 10.):
                    with self.subTest(clearance=clearance, contacts=contacts, force=force):
                        action = native.positive_control_rates(command, goal, force, velocity,
                            root_x=.04, cold_root_x=0., reference_velocity=reference, target_contacts=contacts)
                        np.testing.assert_array_equal(action[:2], baseline[:2])
                        expected = min(baseline[2], .2) if contacts else baseline[2]
                        self.assertEqual(action[2], expected)
                        issued = native.integrate_rates(command, action)
                        self.assertAlmostEqual((issued[2]-command[2])/native.DT, expected*.01)
        goal = np.array([.04, 0., .01])
        unstable = np.r_[.03, np.zeros(30)]
        for force, actual_velocity, ref in ((np.nextafter(10., np.inf), velocity, reference),
                (5., unstable, reference), (5., velocity, np.full(25, .04))):
            action = native.positive_control_rates(command, goal, force, actual_velocity,
                root_x=.04, cold_root_x=0., reference_velocity=ref, target_contacts=1)
            self.assertEqual(action[2], 0.)
        np.testing.assert_array_equal(command, [0., 1., 0.])
        np.testing.assert_array_equal(velocity, np.zeros(31))
        np.testing.assert_array_equal(reference, np.zeros(25))

    def test_whole_box_sat_and_strict_unload(self):
        identity, size = np.eye(3), np.array([.1, .1, .1])
        self.assertAlmostEqual(native.box_gap(np.zeros(3), identity, size, np.array([0., 0., .2002]), identity, size), .0002)
        self.assertLess(native.box_gap(np.zeros(3), identity, size, np.array([0., 0., .19]), identity, size), 0.)
        f = dict(contacts=0, assembled_contacts=0, gap_m=.000201, source_normal_N=0., all_normal_N=0., resultant_N=0.)
        self.assertTrue(native._unloaded(f))
        for key, value in (("contacts", 1), ("assembled_contacts", 1), ("gap_m", .0002),
                           ("source_normal_N", 1.000001), ("resultant_N", 1.000001),
                           ("all_normal_N", 1.000001), ("gap_m", np.nan), ("source_normal_N", -.1)):
            self.assertFalse(native._unloaded(f | {key: value}), (key, value))
        self.assertTrue(native._unloaded(f | dict(source_normal_N=1., all_normal_N=1., resultant_N=1.)))

    def test_stable_limits_are_original(self):
        for index, bound in ((0, .02), (3, .05), (6, .1)):
            velocity = np.zeros(31)
            velocity[index] = bound
            self.assertTrue(native._stable(velocity))
            velocity[index] += 1e-8
            self.assertFalse(native._stable(velocity))

    def test_fixed_horizon_thresholds_and_first_sample_zero_elapsed(self):
        rows = [dict(ready=True, unloaded=True)]*5000
        metrics = dict(valid_support_fraction=.999, stable_fraction=.9)
        self.assertTrue(native._qualification(rows, metrics, "HORIZON", False)[0])
        self.assertFalse(native._qualification(rows[:-1], metrics, "HORIZON", False)[0])
        self.assertFalse(native._qualification(rows, metrics, "PHYSICAL_FAILURE", False)[0])
        for field, value in (("valid_support_fraction", .998999), ("stable_fraction", .899999)):
            self.assertFalse(native._qualification(rows, metrics | {field: value}, "HORIZON", False)[0])
        # Only 250 clear samples span .498s. A 251st actual sample is mandatory.
        short = rows.copy()
        short[-251] = dict(ready=True, unloaded=False)
        self.assertFalse(native._qualification(short, metrics, "HORIZON", False)[0])
        self.assertTrue(native._qualification(short, metrics, "HORIZON", True)[0])
        outside = rows.copy()
        outside[-252] = dict(ready=False, unloaded=False)
        self.assertTrue(native._qualification(outside, metrics, "HORIZON", False)[0])
        not_ready = rows.copy()
        not_ready[-1] = dict(ready=False, unloaded=True)
        self.assertFalse(native._qualification(not_ready, metrics, "HORIZON", False)[0])

    def redistribution_rows(self):
        row = dict(ready=True, unloaded=False, target_foot="LEFT_FOOT",
            applied=dict(feet=dict(LEFT_FOOT=dict(source_normal_N=142.))),
            endpoint=dict(feet=dict(LEFT_FOOT=dict(source_normal_N=142.))))
        rows = [row]*5000
        rows[0] = copy.deepcopy(row)
        rows[0]["applied"]["feet"]["LEFT_FOOT"]["source_normal_N"] = 335.
        rows[0]["endpoint"]["feet"]["LEFT_FOOT"]["source_normal_N"] = 200.
        return rows, dict(valid_support_fraction=1., stable_fraction=1.)

    def test_redistribution_full_horizon_first_applied_baseline_and_both_epochs(self):
        rows, metrics = self.redistribution_rows()
        self.assertTrue(native._redistribution_qualification(rows, metrics, "HORIZON")[0])
        self.assertFalse(native._qualification(rows, metrics, "HORIZON", False)[0])
        self.assertFalse(native._redistribution_qualification(rows[:3000], metrics, "HORIZON")[0])
        self.assertFalse(native._redistribution_qualification(rows, metrics, "PHYSICAL_FAILURE")[0])
        for key, value in (("valid_support_fraction", .998999), ("stable_fraction", .899999)):
            self.assertFalse(native._redistribution_qualification(rows, metrics | {key: value}, "HORIZON")[0])
        for epoch in ("applied", "endpoint"):
            for force, passes in ((167.5, True), (np.nextafter(167.5, np.inf), False),
                                  (-1., False), (np.nan, False), (None, False)):
                with self.subTest(epoch=epoch, force=force):
                    changed = rows.copy()
                    changed[-1] = copy.deepcopy(rows[-1])
                    changed[-1][epoch]["feet"]["LEFT_FOOT"]["source_normal_N"] = force
                    self.assertEqual(native._redistribution_qualification(changed, metrics, "HORIZON")[0], passes)

    def test_redistribution_needs_251_final_samples_and_positive_finite_baseline(self):
        rows, metrics = self.redistribution_rows()
        for force in (0., -1., np.nan, np.inf, None):
            changed = rows.copy()
            changed[0] = copy.deepcopy(rows[0])
            changed[0]["applied"]["feet"]["LEFT_FOOT"]["source_normal_N"] = force
            self.assertFalse(native._redistribution_qualification(changed, metrics, "HORIZON")[0])
        self.assertFalse(native._redistribution_qualification([], metrics, "HORIZON")[0])
        short = rows.copy()
        short[-251] = copy.deepcopy(rows[-251])
        short[-251]["applied"]["feet"]["LEFT_FOOT"]["source_normal_N"] = 335.
        qualified, failures, duration = native._redistribution_qualification(short, metrics, "HORIZON")
        self.assertFalse(qualified)
        self.assertAlmostEqual(duration, .498)
        outside = rows.copy()
        outside[-252] = copy.deepcopy(rows[-252])
        outside[-252]["endpoint"]["feet"]["LEFT_FOOT"]["source_normal_N"] = 335.
        self.assertTrue(native._redistribution_qualification(outside, metrics, "HORIZON")[0])
        self.assertAlmostEqual(native._redistribution_qualification(outside, metrics, "HORIZON")[2], .5)
        not_ready = rows.copy()
        not_ready[-1] = dict(rows[-1], ready=False)
        self.assertFalse(native._redistribution_qualification(not_ready, metrics, "HORIZON")[0])

    def test_numpy_mapper_is_cold_and_bounded(self):
        q = np.r_[0., -.6, 1., 1., 0., 0., 0., np.zeros(25)]
        q[7+3:7+13] = [1.9, 0., 0., .3, -.6]*2
        q[7+13:] = [1.2, 0., 0., 1.4, .2, 0.]*2
        frames = posture._frames(q[:3], np.eye(3), q[7:], np)
        original = q.copy()
        result = posture.weight_shift_requests(q, q[7:], 0., 0., 0, *frames,
            np.tile([-3., 3.], (25, 1)), NAMES, reference_tau_s=1.5, action_scale=.25, xp=np)
        self.assertTrue(result.valid)
        np.testing.assert_array_equal(result.motor_requests, np.zeros(25))
        np.testing.assert_array_equal(q, original)
        shifted = posture.weight_shift_requests(q, q[7:], .005, .001, 0, *frames,
            np.tile([-3., 3.], (25, 1)), NAMES, reference_tau_s=1.5, action_scale=.25, xp=np)
        self.assertTrue(shifted.valid)
        self.assertTrue(np.all(np.abs(shifted.motor_requests) <= 1.))
        self.assertTrue(np.any(shifted.motor_requests != 0.))
        measured_y = float(q[1]+.014)
        corrected = posture.weight_shift_requests(q, q[7:], .005, .001, 0, *frames,
            np.tile([-3., 3.], (25, 1)), NAMES, reference_tau_s=1.5, action_scale=.25,
            measured_root_y=measured_y, xp=np)
        self.assertTrue(corrected.valid)
        self.assertAlmostEqual(float(corrected.virtual_root_position[1]), measured_y)
        substituted = q.copy()
        substituted[1] = measured_y
        invalid = posture.weight_shift_requests(substituted, q[7:], .005, .001, 0, *frames,
            np.tile([-3., 3.], (25, 1)), NAMES, reference_tau_s=1.5, action_scale=.25,
            measured_root_y=measured_y, xp=np)
        self.assertFalse(invalid.valid)
        np.testing.assert_array_equal(q, original)

    def test_raw_contact_counts_and_signed_force_include_unknown_and_unassembled(self):
        b = FakeBackend(Budget())
        m, d, manager = b.model, b.data, b.manager
        frame = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
        def contact(g1, g2, assembled=True):
            return SimpleNamespace(geom1=g1, geom2=g2, efc_address=0 if assembled else -1,
                frame=frame.reshape(9), pos=np.zeros(3), dist=0., wrench=np.array([10., 2., 3., 0., 0., 0.]))
        # Source, unknown wall, a second shoe geom, and unassembled zero-force contact.
        d.contact = [contact(6, 2), contact(2, 9), contact(9, 8), contact(8, 9, False)]
        groups = {l: native._limb_geoms(m, l) for l in Limb}
        self.assertEqual(groups[Limb.LEFT_FOOT], {2, 8})
        sample = native._measure(b, m, d, b.scene, manager, b.scene.start_configuration, groups)
        foot = sample["feet"][Limb.LEFT_FOOT]
        self.assertEqual(foot["contacts"], 4)
        self.assertEqual(foot["assembled_contacts"], 3)
        self.assertEqual(foot["source_normal_N"], 10.)
        self.assertEqual(foot["all_normal_N"], 30.)
        np.testing.assert_array_equal(foot["source_force_world_N"], [2., 3., 10.])
        np.testing.assert_array_equal(foot["all_force_world_N"], [2., 3., 10.])
        np.testing.assert_array_equal(sample["native_contacts"][1]["force_world_on_geom1_N"], [-2., -3., -10.])
        self.assertFalse(native._unloaded(foot))
        self.assertFalse(sample["native_contacts"][-1]["assembled"])
        np.testing.assert_array_equal(sample["native_contacts"][-1]["wrench_contact_frame_on_geom2"], np.zeros(6))
        self.assertEqual(manager._fatigue_step_count, 0)
        d.contact.append(contact(2, 1))
        self_contact = native._measure(b, m, d, b.scene, manager, b.scene.start_configuration, groups)
        self.assertFalse(self_contact["native_contacts"][-1]["external_between_roots"])
        self.assertEqual(self_contact["feet"][Limb.LEFT_FOOT]["contacts"], 5)
        np.testing.assert_array_equal(self_contact["feet"][Limb.LEFT_FOOT]["all_force_world_N"], np.zeros(3))
        np.testing.assert_array_equal(self_contact["external_world_on_actor_N"][2], [2., 3., 10.])
        def jac(model, data, matrix, jr, point, body):
            if body == 4:
                matrix[:, :3] = np.eye(3)
        b.mujoco.mj_jac = jac
        applied = native._measure(b, m, d, b.scene, manager, b.scene.start_configuration, groups,
            velocity=np.r_[.02, np.zeros(30)])
        self.assertAlmostEqual(applied["feet"][Limb.LEFT_FOOT]["tangential_speed_max_m_s"], .02)
        self.assertFalse(native._support_valid(applied, "LEFT_FOOT"))
        self.assertFalse(np.any(d.qvel))

    def test_measured_allocation_uses_current_geometry_gravity_caps_and_drops_target(self):
        budget = Budget()
        b = FakeBackend(budget)
        m, d, manager = b.model, b.data, b.manager
        b.target = "LEFT_FOOT"
        measurement = b.measure(b, m, d, b.scene, manager, b.scene.start_configuration, {})
        points = {Limb.LEFT_FOOT: [(.11, .12, .13), (.13, .14, .15)],
                  Limb.RIGHT_FOOT: [(.21, .22, .23), (.23, .24, .25)]}
        for l in points:
            measurement["feet"][l]["sensor"] = SimpleNamespace(slipping=False,
                contacts=[SimpleNamespace(point=p, admissible=True, region_id=b.scene.start_configuration[l]) for p in points[l]])
        calls, jac_points = [], []
        def jac_body(model, data, jac, jr, body):
            jac[:, :3] = np.eye(3)
            jac[:, 6:9] = .01*body*np.eye(3)
        def jac_point(model, data, jac, jr, point, body):
            jac[:, :3] = np.eye(3)
            jac[:, 6:9] = .1*body*np.eye(3)
            jac_points.append(np.array(point).copy())
        def allocator(root, root_bias, nominal, **kwargs):
            calls.append(dict(root_bias=root_bias.copy(), nominal=np.array(nominal), **kwargs))
            return np.zeros(len(nominal)), dict(fake=True)
        b.mujoco.mj_jacBodyCom, b.mujoco.mj_jac = jac_body, jac_point
        b.allocate_support_forces = allocator
        manager.stamina[Limb.LEFT_HAND] = .5
        cold = np.array([[9., 8., 7.], [6., 5., 4.]])
        original = d.qpos.copy()
        for low in (True, False):
            jac_points.clear()
            torque, plan = native._allocation(b, m, d, b.scene, manager, b.scene.start_configuration,
                measurement, cold, Limb.LEFT_FOOT, low)
            self.assertEqual(len(plan["support_order"]), 3 if low else 4)
            self.assertEqual("LEFT_FOOT" in plan["support_order"], not low)
            self.assertEqual(calls[-1]["hand_capacities"][1 if low else 2], 150.)
            np.testing.assert_allclose(calls[-1]["root_bias"][:3], [0., 0., 490.5])
            np.testing.assert_allclose(jac_points[0], [.22, .23, .24] if low else [.12, .13, .14])
            self.assertEqual(len(calls[-1]["foot_constraints"]), 1 if low else 2)
            self.assertTrue(all(friction == 1.2 for rotation, friction in calls[-1]["foot_constraints"].values()))
            np.testing.assert_allclose(torque[:3], [0., 0., 13.2435])
        measurement["feet"][Limb.LEFT_FOOT]["sensor"].contacts = []
        jac_points.clear()
        native._allocation(b, m, d, b.scene, manager, b.scene.start_configuration,
            measurement, cold, Limb.LEFT_FOOT, False)
        np.testing.assert_array_equal(jac_points[0], cold[0])
        measurement["feet"][Limb.RIGHT_FOOT]["sensor"].contacts = []
        with self.assertRaisesRegex(ValueError, "Stationary measured"):
            native._allocation(b, m, d, b.scene, manager, b.scene.start_configuration,
                measurement, cold, Limb.LEFT_FOOT, True)
        np.testing.assert_array_equal(d.qpos, original)
        self.assertFalse(np.any(d.qfrc_applied))
        self.assertFalse(np.any(d.xfrc_applied))

    def test_task_pressure_center_weights_positive_source_sole_contacts_and_rejects_missing_stationary(self):
        b = FakeBackend(Budget())
        b.target = "LEFT_FOOT"
        model, data, manager = b.model, b.data, b.manager
        intent = b.scene.start_configuration
        sample = b.measure(b, model, data, b.scene, manager, intent, {})
        rotation = np.array([[1., 0., 0.], [0., math.cos(.4), -math.sin(.4)],
                             [0., math.sin(.4), math.cos(.4)]])
        for index, limb in enumerate((Limb.LEFT_FOOT, Limb.RIGHT_FOOT)):
            shoe = model.geom(limb.value.lower()+"_geom")
            data.geom_xpos[shoe.id] = [.2+.3*index, -.4, .5]
            data.geom_xmat[shoe.id] = rotation.reshape(9)

        def contact(limb, local, normal_force, **changes):
            shoe = model.geom(limb.value.lower()+"_geom")
            values = dict(point=tuple(data.geom_xpos[shoe.id]+rotation@local), normal_force=normal_force,
                admissible=True, region_id=intent[limb])
            return SimpleNamespace(**(values | changes))

        contacts = {limb: [contact(limb, [-.01, 0., -.02], 10.), contact(limb, [.01, 0., -.02], 30.)]
            for limb in (Limb.LEFT_FOOT, Limb.RIGHT_FOOT)}
        for limb, values in contacts.items():
            sample["feet"][limb]["sensor"] = SimpleNamespace(slipping=False, contacts=list(values))
        jac_points = []
        b.mujoco.mj_jacBodyCom = lambda m, d, jac, jr, body: jac.fill(0.)
        def jac_point(m, d, jac, jr, point, body):
            jac_points.append(np.array(point).copy())
            jac.fill(0.)
        b.mujoco.mj_jac = jac_point
        b.allocate_support_forces = lambda root, bias, nominal, **kw: (np.zeros(len(nominal)), dict(fake=True))
        cold = np.array([[9., 8., 7.], [6., 5., 4.]])
        original = {key: getattr(data, key).copy() for key in
            ("qpos", "qvel", "ctrl", "qfrc_applied", "xfrc_applied", "eq_active")}
        for pressure in (False, True):
            for low in (True, False):
                jac_points.clear()
                torque, plan = native._allocation(b, model, data, b.scene, manager, intent,
                    sample, cold, Limb.LEFT_FOOT, low, use_pressure_center=pressure)
                first = Limb.RIGHT_FOOT if low else Limb.LEFT_FOOT
                shoe = model.geom(first.value.lower()+"_geom")
                expected = data.geom_xpos[shoe.id]+rotation@np.array([.005 if pressure else 0., 0., -.02])
                np.testing.assert_allclose(plan["points_world_m"][0], expected, atol=1e-14)
                np.testing.assert_allclose(jac_points[0], expected, atol=1e-14)
                self.assertTrue(np.isfinite(plan["points_world_m"]).all())
                self.assertIn("weighted_sole" if pressure else "unweighted_admissible", plan["foot_point_mode"])
                np.testing.assert_array_equal(torque, np.zeros(25))

        stationary = Limb.RIGHT_FOOT
        ignored = [contact(stationary, [0., 0., -.0158], 1000.),
            contact(stationary, [0., 0., -.02], 1000., region_id="not_source"),
            contact(stationary, [0., 0., -.02], 1000., admissible=False),
            contact(stationary, [0., 0., -.02], 0.), contact(stationary, [0., 0., -.02], -100.)]
        sample["feet"][stationary]["sensor"].contacts = contacts[stationary]+ignored
        _, plan = native._allocation(b, model, data, b.scene, manager, intent,
            sample, cold, Limb.LEFT_FOOT, True, use_pressure_center=True)
        expected = np.average([c.point for c in contacts[stationary]], axis=0, weights=[10., 30.])
        np.testing.assert_allclose(plan["points_world_m"][0], expected, atol=1e-14)

        # The low endpoint excludes the selected foot; the hypothetical high endpoint may use its cold point.
        sample["feet"][Limb.LEFT_FOOT]["sensor"].contacts = []
        for low in (True, False):
            _, plan = native._allocation(b, model, data, b.scene, manager, intent,
                sample, cold, Limb.LEFT_FOOT, low, use_pressure_center=True)
            self.assertTrue(np.isfinite(plan["points_world_m"]).all())
            if not low:
                np.testing.assert_array_equal(plan["points_world_m"][0], cold[0])

        invalid = [[], [ignored[3]], [ignored[4]], [ignored[0]], [ignored[1]],
            [contact(stationary, [0., 0., -.02], 10., point=(np.nan, 0., 0.))],
            [contact(stationary, [0., 0., -.02], np.inf)]]
        for values in invalid:
            with self.subTest(contacts=values):
                sample["feet"][stationary]["sensor"].contacts = values
                with self.assertRaises(ValueError):
                    native._allocation(b, model, data, b.scene, manager, intent,
                        sample, cold, Limb.LEFT_FOOT, True, use_pressure_center=True)
        sample["feet"][stationary]["sensor"].contacts = contacts[stationary]
        bad_cold = cold.copy()
        bad_cold[0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            native._allocation(b, model, data, b.scene, manager, intent,
                sample, bad_cold, Limb.LEFT_FOOT, False, use_pressure_center=True)
        for key, value in original.items():
            np.testing.assert_array_equal(getattr(data, key), value)
        self.assertEqual(manager._fatigue_step_count, 0)


class OwnerTests(unittest.TestCase):
    def config_bank(self):
        config = dict(lateral_m=.025, clearance_m=.001, support_fraction=0., decisions=50,
            target_foot="LEFT_FOOT", candidate=0, layout_id="fake", fixture="symmetric_slope15")
        bank = dict(controller=dict(action_scale=.25, reference_tau_s=1.5, reference_velocity_scale=0,
            allocation_period_intervals=50, nominal_feet_fraction=.8),
            starts=[dict(id="fake_start", qpos=Data(Model()).qpos.tolist(),
                preload=[2.]*25, stance_feedforward=[4.]*25)])
        return config, bank

    def execute(self, output, config=None, bank=None, backend_type=FakeBackend, **options):
        default_c, default_bank = self.config_bank()
        c, bank = default_c | (config or {}), bank or default_bank
        budget = Budget()
        b = backend_type(budget, **options)
        b.target = c["target_foot"]
        with patch("builtins.__import__", no_backend_import), patch.object(native, "_backend", return_value=b), \
                patch.object(native, "_measure", side_effect=b.measure), patch.object(native, "_allocation", side_effect=b.allocate):
            report = native.run(c, budget, output, object(), bank)
        return report, b, budget

    def test_full_one_episode_two_epochs_original_references_and_budget(self):
        class TrackingBackend(FakeBackend):
            def step(self, model, data):
                super().step(model, data)
                if self.mapper_calls:
                    cold, lateral, *_ = self.mapper_calls[-1]
                    data.qpos[0] = cold[0]+lateral

        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
            output = Path(directory)
            report, b, budget = self.execute(output, backend_type=TrackingBackend)
            self.assertTrue(report["complete"])
            self.assertTrue(report["physical_valid"])
            self.assertTrue(report["unload_qualified"])
            self.assertFalse(report["four_point_hold_qualified"])
            self.assertEqual(b.steps, 6250)
            self.assertEqual(b.initializations, 1)
            self.assertEqual(budget.counts, dict(episodes=1, policy_decisions=50))
            self.assertEqual((budget.entries, budget.exits), (1, 1))
            self.assertEqual(report["fatigue_steps"], 6250)
            self.assertEqual(report["task_intervals"], 5000)
            self.assertEqual(report["duration_s"], 12.5)
            np.testing.assert_allclose(report["final_command"], [.025, 0., .001], atol=1e-13)
            self.assertEqual(len(b.knots), 5000)
            np.testing.assert_array_equal(b.knots[0], np.r_[.1, np.zeros(25)])
            self.assertEqual([v[0] for v in b.allocation_calls if v[1]], list(range(1250, 6250, 50)))
            self.assertTrue(all(t == fatigue for t, low, fatigue, pressure in b.allocation_calls))
            self.assertTrue(all(pressure == (t >= 1250) for t, low, fatigue, pressure in b.allocation_calls))
            self.assertTrue(all(np.array_equal(q, b.mapper_calls[0][0]) for q, *_ in b.mapper_calls))
            for step in (1, 1250, 1251, 6250):
                calls = b.manager.calls
                self.assertLess(calls.index(("fatigue", step)), calls.index(("applied_measure", step)))
                self.assertLess(calls.index(("applied_measure", step)), calls.index(("endpoint_release", step)))
            self.assertEqual(set(p.name for p in output.iterdir()),
                {"qualification.json", "native-trace.npz", "native-samples.jsonl", "model.xml"})
            self.assertEqual(json.loads((output/"qualification.json").read_text()), report)
            with (output/"native-samples.jsonl").open() as stream:
                first = json.loads(next(stream))
                for _ in range(1249):
                    last_preparation = json.loads(next(stream))
                first_task = json.loads(next(stream))
            self.assertEqual(first["readiness_s"], 0.)
            self.assertGreater(last_preparation["readiness_s"], .5)
            self.assertEqual(first_task["readiness_s"], 0.)
            self.assertEqual(first_task["phase"], "task_unload")
            with np.load(output/"native-trace.npz", allow_pickle=False) as trace:
                self.assertEqual(trace["qpos"].shape, (6251, 32))
                np.testing.assert_allclose(trace["time_s"], np.arange(6251)*.002, atol=1e-12)
                np.testing.assert_array_equal(trace["support_force_order"], native.LIMBS)
                self.assertEqual(trace["applied_external_world_on_actor_N"].shape, (6250, 4, 3))
                self.assertEqual(trace["endpoint_foot_contacts"].shape, (6250, 2))
            effort = report["scoring_metrics"]
            self.assertEqual(effort["duration_s"], 10.)
            self.assertEqual(effort["valid_support_fraction"], 1.)
            self.assertEqual(effort["absolute_work_J"], 0.)
            self.assertGreater(effort["arm_effort"]["normalized_torque_squared_time_mean"], 0.)
            self.assertFalse(report["closed_loop_policy_inference"])
            self.assertEqual(report["controller"]["revision"], "leg_impedance_pressure_center_v6")
            self.assertEqual(report["controller"]["task_allocation_foot_point"],
                "positive_normal_force_weighted_admissible_source_sole_pressure_center")
            self.assertEqual(report["controller"]["preparation_allocation_foot_point"], "unweighted_admissible_source_contact_mean")
            self.assertEqual(report["controller"]["pressure_center_sole_local_z_over_half_size_max"], -.8)
            self.assertEqual(report["controller"]["mapper_initial_qpos"], "unchanged_cold_q0_strict_cold_FK_validation")
            self.assertFalse(report["controller"]["mapper_measured_root_offsets"])
            self.assertIn("root_y", report["controller"]["mapper_cold_references"])
            self.assertIn("root_z", report["controller"]["mapper_cold_references"])
            self.assertEqual(report["controller"]["impedance_scaled_joint_kinds"], ["hip", "knee", "ankle"])
            self.assertEqual(report["controller"]["leg_stiffness_scale"], 3.)
            self.assertEqual(report["controller"]["leg_damping_scale"], math.sqrt(3.))
            self.assertEqual(report["controller"]["arm_waist_stiffness_scale"], 1.)
            self.assertEqual(report["controller"]["arm_waist_damping_scale"], 1.)
            self.assertEqual(report["controller"]["impedance_application"], "all_preparation_and_task_intervals_no_switch")
            expected_kp, expected_kd, legs = [], [], []
            for name in report["motor_names"]:
                kind = name.removeprefix("left_").removeprefix("right_").split("_")[0]
                leg = any(part in name for part in ("hip_", "knee", "ankle_"))
                legs.append(leg)
                expected_kp.append((3. if leg else 1.)*b.IMPEDANCE_GAINS[kind][0])
                expected_kd.append((math.sqrt(3.) if leg else 1.)*b.IMPEDANCE_GAINS[kind][1])
            self.assertEqual(sum(legs), 12)
            self.assertEqual(len(legs)-sum(legs), 13)
            np.testing.assert_array_equal(report["controller"]["stiffness_Nm_rad"], expected_kp)
            np.testing.assert_array_equal(report["controller"]["damping_Nms_rad"], expected_kd)
            self.assertEqual([tick for tick, _, _ in b.control_calls], list(range(6250)))
            self.assertEqual(len({id(kp) for _, kp, _ in b.control_calls}), 1)
            self.assertEqual(len({id(kd) for _, _, kd in b.control_calls}), 1)
            for index in (0, 1249, 1250, 6249):
                _, kp, kd = b.control_calls[index]
                np.testing.assert_array_equal([kp[n] for n in report["motor_names"]], expected_kp)
                np.testing.assert_array_equal([kd[n] for n in report["motor_names"]], expected_kd)
                for side in ("left", "right"):
                    self.assertEqual(kp[side+"_shoulder_yaw"], 80.)
                    self.assertEqual(kd[side+"_shoulder_yaw"], 12.)
                    self.assertEqual(kp[side+"_hip_pitch"], 480.)
                    self.assertEqual(kd[side+"_hip_pitch"], math.sqrt(3.)*25.)
                self.assertEqual(kp["waist_yaw"], 160.)
                self.assertEqual(kd["waist_yaw"], 25.)
            self.assertEqual(b.IMPEDANCE_GAINS["waist"], (160., 25.))
            self.assertEqual(b.IMPEDANCE_GAINS["shoulder"], (80., 12.))
            np.testing.assert_array_equal(b.model.actuator_gear[:, 0], np.full(25, 100.))
            np.testing.assert_array_equal(b.model.actuator_ctrlrange, np.tile([-1., 1.], (25, 1)))
            np.testing.assert_array_equal(report["motor_limits_Nm"], np.full(25, 100.))
            self.assertEqual(report["scope"], "constant_positive_control")
            self.assertEqual(report["controller"]["clearance_rate_gate"]["source_normal_max_N"], 10.)
            self.assertEqual(report["controller"]["clearance_rate_gate"]["source_normal_epoch"], "pre_command_fresh_endpoint")
            self.assertEqual(report["controller"]["support_intent_rate_gate"]["lateral_error_max_m"], .01)
            self.assertEqual(report["controller"]["support_intent_rate_gate"]["reference_motor_rate_max_rad_s"], .03)
            self.assertEqual(report["controller"]["clearance_rate_gate"]["reference_motor_rate_max_rad_s"], .03)
            self.assertEqual(report["controller"]["clearance_rate_gate"]["loaded_release_positive_action_cap"], .2)
            self.assertEqual(report["controller"]["clearance_rate_gate"]["loaded_release_clearance_rate_max_m_s"], .002)
            self.assertEqual(report["controller"]["clearance_rate_gate"]["contact_free_positive_action_cap"], 1.)
            self.assertTrue(report["controller"]["clearance_rate_gate"]["negative_clearance_unaffected"])

    def test_cold_mapper_ignores_live_y_z_drift_preserves_cold_targets_and_live_pose(self):
        class ColdRootBackend(FakeBackend):
            def initialize_static_reference(self, model, data, scene, profile, q, intent):
                result = super().initialize_static_reference(model, data, scene, profile, q, intent)
                self.cold_qpos = q.copy()
                self.target_frames = []
                data.qpos.flags.writeable = False
                return result

            def step(self, model, data):
                super().step(model, data)
                # Only the fake integration owner may change the live pose.
                data.qpos.flags.writeable = True
                data.qpos[:3] = self.cold_qpos[:3]+[.003, .06+self.steps*1e-6, -.006-self.steps*1e-7]
                data.qpos.flags.writeable = False

            def weight_shift_requests(self, q0, reference, lateral, clearance, foot, hands, normals, feet, shoes, ranges, names, **kwargs):
                self.target_frames.append(tuple(v.copy() for v in (hands, normals, feet, shoes)))
                return super().weight_shift_requests(q0, reference, lateral, clearance, foot,
                    hands, normals, feet, shoes, ranges, names, **kwargs)

        c, bank = self.config_bank()
        bank["starts"][0]["qpos"][:3] = [.2, -.6, 1.2]
        original = copy.deepcopy(bank)
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
            output = Path(directory)
            report, b, budget = self.execute(output, bank=bank, backend_type=ColdRootBackend, release_at=1254)
            with (output/"native-samples.jsonl").open() as stream:
                task = [row for line in stream if (row := json.loads(line))["task_interval_index"] is not None]
            cold = np.array(bank["starts"][0]["qpos"])
            self.assertEqual(len(b.mapper_calls), 4)
            for (q, lateral, clearance, foot), row in zip(b.mapper_calls, task):
                np.testing.assert_array_equal(q, cold)
                self.assertGreater(row["pre_qpos"][1]-cold[1], .05)
                self.assertLess(row["pre_qpos"][2], cold[2])
                self.assertEqual(lateral, row["command"][0])
            expected = Data(b.model)
            expected.qpos[:] = cold
            cold_frames = (np.array([expected.site(n.lower()+"_site").xpos for n in native.LIMBS[:2]]),
                np.array([expected.site(n.lower()+"_site").xmat.reshape(3, 3)[:, 2] for n in native.LIMBS[:2]]),
                np.array([expected.site(n.lower()+"_site").xpos for n in native.LIMBS[2:]]),
                np.array([expected.geom(n.lower()+"_geom").xmat.reshape(3, 3) for n in native.LIMBS[2:]]))
            for targets in b.target_frames:
                for actual, original_frame in zip(targets, cold_frames):
                    np.testing.assert_array_equal(actual, original_frame)
            np.testing.assert_array_equal(b.data.qpos[:3], cold[:3]+[.003, .06+1254e-6, -.006-1254e-7])
            np.testing.assert_array_equal(report["initial_qpos"], cold)
            np.testing.assert_array_equal(report["original_reference_qpos"], cold)
            self.assertEqual(bank, original)
            self.assertEqual(budget.counts, dict(episodes=1, policy_decisions=1))

    def test_unload_and_clearance_feedback_use_measured_shift_committed_motor_rates_and_decisions_only(self):
        class FeedbackBackend(FakeBackend):
            def step(self, model, data):
                super().step(model, data)
                if self.steps >= 1350:
                    data.qpos[0] = .025
                data.qvel[0] = .03 if self.steps == 1350 else 0.

            def direct_motor_knot(self, model, q, v, action, *, dt):
                knot = super().direct_motor_knot(model, q, v, action, dt=dt)
                rates = np.zeros(model.nv)
                rates[:6] = 100.  # Nonmotor reference entries must not enter the settling gate.
                rates[-1] = .03 if self.steps >= 1500 else .04 if self.steps >= 1400 else 0.
                return SimpleNamespace(q_ref=knot.q_ref, qd_ref=rates)

            def measure(self, *args, **kwargs):
                sample = super().measure(*args, **kwargs)
                load = 0. if self.steps >= 1650 else 11. if self.steps < 1350 else 10. if self.steps <= 1550 else 200.
                foot = sample["feet"][Limb(self.target)]
                foot.update(source_normal_N=load, all_normal_N=load, resultant_N=load,
                    source_force_world_N=np.array([0., 0., load]), all_force_world_N=np.array([0., 0., load]))
                if self.steps >= 1650:
                    foot.update(contacts=0, assembled_contacts=0, source_contacts=0, gap_m=.001)
                sample["external_world_on_actor_N"][native.LIMBS.index(self.target), 2] = load
                return sample

        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
            output = Path(directory)
            report, b, budget = self.execute(output, config=dict(target_foot="RIGHT_FOOT", clearance_m=.01),
                backend_type=FeedbackBackend, release_at=1652)
            with (output/"native-samples.jsonl").open() as stream:
                task = [row for line in stream if (row := json.loads(line))["task_interval_index"] is not None]
            for index in (0, 100, 200, 300, 400):
                previous_command = [0., 1., 0.] if index == 0 else task[index-1]["command"]
                baseline = native.goal_rates(previous_command, report["goal_command"])
                self.assertEqual(task[index]["raw_action"][0], baseline[0])
            for index in (0, 100, 200):
                np.testing.assert_array_equal(task[index]["raw_action"][1:], [0., 0.])
            self.assertGreater(abs(task[0]["pre_qpos"][0]-.025), .01)
            self.assertFalse(native._stable(np.array(task[100]["pre_qvel"])))
            self.assertEqual(task[199]["reference_qvel"][-1], .04)
            self.assertTrue(native._stable(np.array(task[200]["pre_qvel"])))
            self.assertTrue(all(r["command"][1] == 1. and r["command"][2] == 0. for r in task[:300]))
            self.assertEqual(task[299]["reference_qvel"][-1], .03)
            self.assertEqual(task[299]["reference_qvel"][0], 100.)
            self.assertGreater(task[300]["raw_action"][1], 0.)
            self.assertEqual(task[300]["raw_action"][2], .2)
            self.assertLess(task[300]["command"][1], 1.)
            self.assertGreater(task[300]["command"][2], 0.)
            self.assertEqual(task[300]["applied"]["feet"]["RIGHT_FOOT"]["source_normal_N"], 200.)
            np.testing.assert_array_equal(task[301]["raw_action"], task[300]["raw_action"])
            self.assertAlmostEqual((task[300]["command"][2]-task[299]["command"][2])/native.DT, .002)
            self.assertEqual(task[400]["raw_action"][2], 1.)
            self.assertEqual(task[400]["applied"]["feet"]["RIGHT_FOOT"]["contacts"], 0)
            self.assertGreater(task[400]["applied"]["feet"]["LEFT_FOOT"]["contacts"], 0)
            self.assertAlmostEqual((task[400]["command"][2]-task[399]["command"][2])/native.DT, .01)
            np.testing.assert_array_equal(task[401]["raw_action"], task[400]["raw_action"])
            self.assertEqual(budget.counts, dict(episodes=1, policy_decisions=5))
            self.assertEqual(report["controller"]["mapper_root_y"], "cold_q0[1]")
            self.assertEqual(report["controller"]["mapper_root_z"], "cold_q0[2]")
            self.assertFalse(report["controller"]["physical_root_writes"])

    def test_four_point_hold_is_separate_not_unload(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
            report, b, budget = self.execute(Path(directory),
                config=dict(lateral_m=0., clearance_m=0., support_fraction=1., target_foot="RIGHT_FOOT"),
                unload=False, low_allocation_failure=True)
            self.assertTrue(report["physical_valid"])
            self.assertTrue(report["four_point_hold_qualified"])
            self.assertFalse(report["unload_qualified"])
            self.assertEqual(report["final_unload_s"], 0.)
            self.assertEqual(budget.counts["episodes"], 1)

    def test_partial_force_reduction_never_becomes_unload_qualification(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
            report, b, budget = self.execute(Path(directory), unload=False, partial=True)
            self.assertTrue(report["complete"])
            self.assertTrue(report["completed_horizon"])
            self.assertFalse(report["physical_valid"])
            self.assertFalse(report["unload_qualified"])
            self.assertTrue(report["partial_unload_only"])
            self.assertEqual(report["final_target_source_normal_N"], 50.)
            self.assertEqual(report["target_force_reduction_N"], 150.)
            self.assertEqual(report["final_unload_s"], 0.)
            self.assertEqual(report["final_force_window"]["applied"]["contacts_max"], 4)

    def test_loaded_redistribution_qualifies_both_feet_without_claiming_full_unload(self):
        class RedistributionBackend(FakeBackend):
            def step(self, model, data):
                super().step(model, data)
                if self.mapper_calls:
                    cold, lateral, *_ = self.mapper_calls[-1]
                    data.qpos[0] = cold[0]+lateral

            def measure(self, *args, **kwargs):
                sample = super().measure(*args, **kwargs)
                if self.steps >= 1251:
                    force = 335. if self.steps < 2250 else 142.
                    foot = sample["feet"][Limb(self.target)]
                    foot.update(source_normal_N=force, all_normal_N=force, resultant_N=force,
                        source_force_world_N=np.array([0., 0., force]), all_force_world_N=np.array([0., 0., force]),
                        tangential_speed_max_m_s=.001, sensor=SimpleFoot(friction_utilization=.4))
                    sample["external_world_on_actor_N"][native.LIMBS.index(self.target), 2] = force
                return sample

        for target in ("LEFT_FOOT", "RIGHT_FOOT"):
            with self.subTest(target=target), tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
                output = Path(directory)
                report, b, budget = self.execute(output,
                    config=dict(lateral_m=.03, support_fraction=.4, clearance_m=0., target_foot=target),
                    backend_type=RedistributionBackend, unload=False)
                self.assertTrue(report["complete"])
                self.assertTrue(report["completed_horizon"])
                self.assertEqual(report["task_goal"], "redistribution")
                self.assertEqual(report["success_kind"], "redistribution")
                self.assertTrue(report["physical_valid"])
                self.assertTrue(report["redistribution_qualified"])
                self.assertFalse(report["unload_qualified"])
                self.assertTrue(report["full_three_point_unmet"])
                self.assertTrue(report["partial_unload_only"])
                self.assertEqual(report["task_intervals"], 5000)
                np.testing.assert_allclose(report["final_command"], [.03, .4, 0.], atol=1e-13)
                self.assertEqual(report["initial_target_source_normal_N"], 335.)
                self.assertEqual(report["initial_force_baseline_epoch"], "first_actual_applied_task_interval")
                self.assertEqual(report["final_target_source_normal_N"], 142.)
                self.assertEqual(report["target_force_reduction_N"], 193.)
                self.assertAlmostEqual(report["target_force_reduction_fraction"], 193./335.)
                self.assertEqual(report["redistribution_criteria"]["target_force_limit_N"], 167.5)
                self.assertFalse(report["redistribution_criteria"]["target_loaded_contact_required"])
                self.assertEqual(report["final_unload_s"], 0.)
                self.assertGreaterEqual(report["final_redistribution_s"], .5)
                self.assertEqual(report["qualification_failures"], [])
                self.assertIn("Final continuous .5s genuine contact-free unload absent", report["unload_qualification_failures"])
                self.assertEqual(budget.counts, dict(episodes=1, policy_decisions=50))
                self.assertEqual(b.initializations, 1)
                for epoch in ("applied", "endpoint"):
                    window = report["final_force_window"][epoch]
                    self.assertEqual(window["sample_count"], 251)
                    self.assertEqual(window["duration_s"], .5)
                    self.assertEqual(window["source_normal_max_N"], 142.)
                    self.assertEqual(window["contacts_max"], 4)
                    self.assertEqual(window["required_three_support_valid_fraction"], 1.)
                    support = window["support_records"][target]
                    self.assertEqual(support["support_valid_fraction"], 1.)
                    self.assertEqual(support["friction_utilization_max"], .4)
                    self.assertEqual(support["loaded_slip_speed_max_m_s"], .001)
                    self.assertTrue(support["friction_measurement_complete"])
                with np.load(output/"native-trace.npz", allow_pickle=False) as trace:
                    foot = int(target == "RIGHT_FOOT")
                    self.assertEqual(trace["applied_foot_source_normal_N"][1250, foot], 335.)
                    self.assertEqual(trace["endpoint_foot_friction_utilization"][-1, foot], .4)
                with (output/"native-samples.jsonl").open() as stream:
                    for line in stream:
                        row = json.loads(line)
                        if row["task_interval_index"] is not None:
                            self.assertEqual(row["phase"], "task_redistribution")
                            self.assertEqual(row["applied"]["feet"][target]["source_normal_N"], 335.)
                            break

    def test_six_second_redistribution_prefix_is_not_qualified(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
            report, b, budget = self.execute(Path(directory),
                config=dict(lateral_m=.03, support_fraction=.4, clearance_m=0., target_foot="RIGHT_FOOT"),
                unload=False, partial=True, release_at=4250)
            self.assertTrue(report["complete"])
            self.assertEqual(report["task_goal"], "redistribution")
            self.assertEqual(report["task_intervals"], 3000)
            self.assertFalse(report["completed_horizon"])
            self.assertFalse(report["physical_valid"])
            self.assertFalse(report["redistribution_qualified"])
            self.assertFalse(report["unload_qualified"])
            self.assertIsNone(report["success_kind"])
            self.assertIn("Full 10s scored horizon not completed", report["qualification_failures"])
            self.assertEqual(budget.counts["episodes"], 1)
            self.assertEqual(b.initializations, 1)

    def test_grasp_release_records_failed_interval_and_does_not_restart(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
            report, b, budget = self.execute(Path(directory), release_at=3)
            self.assertTrue(report["complete"])
            self.assertFalse(report["physical_valid"])
            self.assertEqual(report["status"], "PHYSICAL_FAILURE")
            self.assertEqual(report["fatigue_steps"], 3)
            self.assertEqual(report["integrated_intervals"], 3)
            self.assertEqual(budget.counts, dict(episodes=1, policy_decisions=0))
            self.assertEqual(b.initializations, 1)
            self.assertEqual(len(report["grasp_releases"]), 1)
            with np.load(Path(directory)/"native-trace.npz", allow_pickle=False) as trace:
                self.assertFalse(trace["eq_active"][-1, 0])

    def test_checkpoint_requires_selected_sealed_export_before_import_or_charge(self):
        c, bank = self.config_bank()
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory, patch.object(native, "_backend", side_effect=AssertionError("backend")):
            budget = Budget()
            with self.assertRaisesRegex(ValueError, "sealed export"):
                native.run(c | dict(checkpoint="sealed/checkpoint"), budget, Path(directory), None, bank)
            self.assertEqual(budget.counts["episodes"], 0)

    def test_unmeasurable_physical_interval_is_recorded_not_retried_or_certified(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
            output = Path(directory)
            report, b, budget = self.execute(output, measurement_failure_at=3)
            self.assertTrue(report["complete"])
            self.assertFalse(report["physical_valid"])
            self.assertEqual(report["integrated_intervals"], 3)
            self.assertEqual(report["measured_intervals"], 2)
            self.assertEqual(report["fatigue_steps"], 3)
            self.assertIsNone(report["failed_interval"]["applied"])
            self.assertFalse(report["failed_interval"]["measurement_complete"])
            self.assertFalse(report["full_trajectory_metrics"]["measurement_complete"])
            self.assertEqual(report["full_trajectory_metrics"]["unmeasured_intervals"], 1)
            self.assertAlmostEqual(report["full_trajectory_metrics"]["valid_support_fraction"], 2./3.)
            self.assertEqual(b.initializations, 1)
            self.assertEqual(budget.counts["episodes"], 1)
            with (output/"native-samples.jsonl").open() as stream:
                records = [json.loads(line) for line in stream]
            self.assertEqual(len(records), 3)
            self.assertFalse(records[-1]["measurement_complete"])

    def test_validation_rejects_budget_parity_and_gpu_authority_drift(self):
        c, bank = self.config_bank()
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory, patch.object(native, "_backend", side_effect=AssertionError("backend")):
            for changes in (dict(decisions=49), dict(target_foot="alternating"), dict(clearance_m=.02), dict(lateral_m=.18), dict(perturb=True)):
                budget = Budget()
                with self.assertRaises(ValueError):
                    native.run(c | changes, budget, Path(directory), None, bank)
                self.assertEqual(budget.counts["episodes"], 0)
            for changes in (dict(action_scale=.5), dict(reference_tau_s=1.), dict(allocation_period_intervals=49)):
                budget = Budget()
                with self.assertRaises(ValueError):
                    native.run(c, budget, Path(directory), None, bank | dict(controller=bank["controller"] | changes))
                self.assertEqual(budget.counts["episodes"], 0)

    def test_episode_is_nonrefundable_if_backend_setup_fails(self):
        c, bank = self.config_bank()
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory, patch.object(native, "_backend", side_effect=RuntimeError("setup")):
            budget = Budget()
            with self.assertRaisesRegex(RuntimeError, "setup"):
                native.run(c, budget, Path(directory), None, bank)
            self.assertEqual(budget.counts["episodes"], 1)


if __name__ == "__main__":
    unittest.main()
