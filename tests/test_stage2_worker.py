"""Read-only history and fake workers only: no engines, optimizers or accounts.

PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python tests/test_stage2_worker.py
"""
from collections import namedtuple
from copy import deepcopy
import ast
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("stage2_worker_under_test", ROOT / "scripts/stage2_worker.py")
w = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(w)
ORIGINAL_IMPORT = __import__


def forbidden_engines(name, *args, **kwargs):
    if name.split(".")[0] in ("boulder_v1", "mujoco", "jax", "warp", "torch", "optax"):
        raise AssertionError("No backend imports in these tests: " + name)
    return ORIGINAL_IMPORT(name, *args, **kwargs)


def physical_row(start="a", foot="LEFT_FOOT", **changes):
    return dict(start_id=start, target_foot=foot, task_goal="unload", duration_s=10., actual_duration_s=10.,
        valid_contact_s=10., stable_s=9.5, readiness_s=.6, failure=0, success=True,
        torque_measurement_valid=True, operational_abort=False, target_force_initial_N=80.,
        target_force_reduction_fraction=1., bad_contact_s=0.,
        target_force_applied_N=.1, target_force_endpoint_N=.2,
        applied_contact_valid=True, endpoint_contact_valid=True,
        foot_load_applied_min_N=[30., 30.], foot_load_endpoint_min_N=[30., 30.],
        foot_slip_max_m_s=[0., 0.], readiness_contract="weight_shift_three_support_v1",
        unload_window=dict(duration_s=.6, gap_min_m=.001, normal_force_max_N=.1,
            resultant_force_max_N=.2, assembled_contacts_max=0, both_epochs_measured=True,
            other_three_valid_fraction=1., ready_s=.6)) | changes


def redistribution_row(start="a", foot="LEFT_FOOT", **changes):
    return physical_row(start, foot, task_goal="redistribution", redistribution_window_s=.6,
        readiness_contract="weight_shift_redistribution_support_v1", target_force_applied_N=32.,
        target_force_endpoint_N=31., target_force_reduction_fraction=.6,
        unload_window=dict(duration_s=0., gap_min_m=0., normal_force_max_N=32., resultant_force_max_N=32.,
            assembled_contacts_max=1, both_epochs_measured=True, other_three_valid_fraction=1., ready_s=0.)) | changes


def bank_document(region="anchor15"):
    rules = w._curriculum().contract()
    source = json.loads((ROOT / rules["foundation"]["source_bank"]).read_text())
    layout = w._curriculum().layout_candidate(source["fixture_metadata"]["scene"], region)
    metadata = deepcopy(source["fixture_metadata"])
    metadata["scene"] = deepcopy(layout["scene"])
    metadata["mjcf_xml"] = "<mujoco/>"
    digest = __import__("hashlib").sha256(metadata["mjcf_xml"].encode()).hexdigest()
    metadata["model_xml_sha256"] = digest
    layout.update(model_sha256=digest, profile_sha256=w._digest(metadata["profile"]))
    starts = []
    for index, (name, split) in enumerate((("a", "train"), ("b", "train"), ("h", "heldout"))):
        qpos = deepcopy(metadata["seed_qpos"])
        qpos[0] += .1 * index
        starts.append(dict(id=name, split=split, qpos=qpos, physical_validated=True))
    return dict(schema="stage1_pose_bank_v1", fixture="symmetric_slope15", layout=layout,
        fixture_metadata=metadata, physical_parameters=metadata["profile"], model_xml_sha256=digest,
        starts=starts, controller=dict(action_scale=.25, action_mode="motor_rates", reference_velocity_scale=0),
        reward=dict(pelvis_goal_z=.8), rejected=[], authoring=dict(optimizer_calls=0))


def qualified_bank(region="anchor15", task_goal="unload"):
    bank = bank_document(region)
    q = dict(training_gate=True, task_goal=task_goal, redistribution_gate=task_goal == "redistribution",
        unload_gate=task_goal == "unload", geometry_id=bank["layout"]["geometry_id"],
        model_sha256=bank["model_xml_sha256"], qualifications={},
        source_admitted_start_ids=[s["id"] for s in bank["starts"]], source_rejected_start_ids=[],
        all_proposed_start_ids=[s["id"] for s in bank["starts"]])
    for start in bank["starts"]:
        controls = {}
        for foot in w.FEET:
            row = (redistribution_row if task_goal == "redistribution" else physical_row)(
                start["id"], foot, geometry_id=q["geometry_id"], model_sha256=q["model_sha256"])
            goal = [.03 if foot == "LEFT_FOOT" else -.03, .4, 0.] if task_goal == "redistribution" else [
                .06 if foot == "LEFT_FOOT" else -.06, 0., .005]
            row["goal_command"] = goal
            controls[foot] = dict(goal=goal, evidence=[row])
        source = [physical_row(start["id"], foot, task_goal=task_goal, failure=14, success=False,
            geometry_id=q["geometry_id"], model_sha256=q["model_sha256"],
            target_force_applied_N=80., target_force_endpoint_N=80.) for foot in w.FEET]
        q["qualifications"][start["id"]] = dict(split=start["split"], four_point_hold=True,
            source_evidence=source, positive_controls=controls if task_goal == "unload" else {},
            partial_controls=controls if task_goal == "redistribution" else {},
            positive_trials=[r for control in controls.values() for r in control["evidence"]])
    bank["stage2_qualification"] = q
    return bank


def config(operation="validate", **changes):
    return dict(operation=operation, mode=w.OPERATIONS[operation], bank_job="bank", checkpoint_job=None,
        checkpoint=None, trace_job=None, fixture="symmetric_slope15", layout_id="anchor15",
        target_foot="LEFT_FOOT", phase="anchor", nworld=6, seed=0, updates=0, horizon=2,
        decisions=500, repeats=1, candidate=0, perturb=False, lateral_m=0., support_fraction=1.,
        clearance_m=0., policy_lr=.0002, action_scale=1., variant=0, reward_variant="rest") | changes


class Budget:
    def __init__(self, quota=100000):
        self.actual = dict(policy_decisions=0, optimizer_updates=0)
        self.job = dict(id="current", quota=dict(policy_decisions=quota), runtime_cap_s=1800)

    def charge(self, counter, amount=1):
        assert type(amount) is int and amount >= 0
        self.actual[counter] += amount
        if counter == "policy_decisions":
            assert self.actual[counter] <= self.job["quota"][counter]


class Supervisor:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.jobs = {}
        rules = w._curriculum().contract()
        source = ROOT / rules["foundation"]["source_bank"]
        self.rules = dict(old_account_sha256={str(source): w._sha(source)})

    def get(self, identity):
        return self.jobs[identity]

    def producer(self, identity, operation, files, **changes):
        directory = self.directory / identity
        directory.mkdir()
        for name, value in files.items():
            path = directory / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(value if isinstance(value, bytes) else json.dumps(value).encode())
        job = dict(id=identity, state="succeeded", config=config(operation, **changes), output=str(directory),
            details=dict(files={name: w._sha(directory / name) for name in files}))
        self.jobs[identity] = job
        return job


Data = namedtuple("Data", "qpos qvel ctrl eq_active")
Stance = namedtuple("Stance", "metrics start_index")
State = namedtuple("State", "data stance done failure ticks operational_abort moving support_fraction reference rate stamina")


class FakeJax:
    @staticmethod
    def vmap(f):
        return lambda values: np.stack([f(value) for value in values])

    class random:
        @staticmethod
        def PRNGKey(seed):
            return np.array([0, seed], np.uint32)

        @staticmethod
        def fold_in(key, index):
            return np.array([index, key[1]], np.uint32)

    @staticmethod
    def jit(f):
        return f

    @staticmethod
    def block_until_ready(value):
        return value

    @staticmethod
    def device_get(value):
        return value

    @staticmethod
    def clear_caches():
        pass

    class lax:
        @staticmethod
        def cond(condition, yes, no, operand):
            return yes(operand) if condition else no(operand)

        @staticmethod
        def scan(f, carry, xs):
            records = []
            for x in xs:
                carry, record = f(carry, x)
                records.append(record)
            return carry, tuple(np.stack(v) for v in zip(*records))


class FakeEnv:
    decision_dt, horizon_s, decimation = .02, 10., 10

    def __init__(self, nworld=6, bank=None, fail_after=None, **options):
        self.nworld = nworld
        self.bank = bank or bank_document()
        self.starts = self.bank["starts"]
        self.task_goal = options.get("task_goal", self.bank.get("stage2_qualification", {}).get("task_goal", "unload"))
        self.active_actions = 2 if self.task_goal == "redistribution" else 3
        self._bank_qpos = np.asarray([s["qpos"] for s in self.starts])
        self.prep_valid = [True] * len(self.starts)
        self.prep_report = dict(fake=True)
        self.contracts = dict(fake=True,
            controller=dict(id="boulder_gpu_weight_shift_measured_posture_v3", revision=3))
        self.identity = dict(xml=self.bank["fixture_metadata"]["mjcf_xml"])
        self.fail_after = fail_after
        self.calls = self.policy_calls = 0
        self.options = options

    def initial(self):
        n = self.nworld
        indices = np.arange(n) // 2 % len(self.starts)
        q = self._bank_qpos[indices].copy()
        return State(Data(q, np.zeros((n, 31)), np.zeros((n, 25)), np.ones((n, 2), bool)),
            Stance(dict(lateral_command_m=np.zeros(n), clearance_command_m=np.zeros(n),
                target_force_applied_N=np.full(n, 80.), target_force_endpoint_N=np.full(n, 80.),
                target_contacts_applied=np.ones(n, int), target_contacts_endpoint=np.ones(n, int),
                three_support_ready=np.zeros(n, bool)),
                indices), np.zeros(n, bool), np.zeros(n, int),
            np.zeros(n, int), np.zeros(n, bool), np.arange(n) % 2 + 2, np.ones(n),
            q[:, 7:].copy(), np.zeros((n, 25)), np.tile([.93, .87], (n, 1)))

    def step(self, state, held):
        self.calls += 1
        ticks = np.where(state.done, state.ticks, state.ticks + 10)
        limit = 5000 if self.fail_after is None else self.fail_after * 10
        done = state.done | (ticks >= limit)
        fail = np.where(done, 14 if self.fail_after is None else 3, state.failure)
        return state._replace(ticks=ticks, done=done, failure=fail)

    def summarize(self, state):
        rows = []
        for i in range(self.nworld):
            duration = float(state.ticks[i]) * .002
            row = (redistribution_row if self.task_goal == "redistribution" else physical_row)(
                self.starts[int(state.stance.start_index[i])]["id"], w.FEET[int(state.moving[i])-2],
                duration_s=duration, actual_duration_s=duration, valid_contact_s=duration,
                stable_s=duration, failure=int(state.failure[i]), success=False)
            rows.append(row)
        return {k: [r[k] for r in rows] for k in rows[0]}

    def metric_summary(self, state):
        raise AssertionError("Inherited metric_summary must never be used")

    def validate_preparation(self):
        pass


class BaselineData(namedtuple("BaselineData", "qpos qvel ctrl eq_active time qfrc_applied xfrc_applied")):
    __slots__ = ()

    def replace(self, **changes):
        return self._replace(**changes)


BaselineLocal = namedtuple("BaselineLocal", "start_index key episode origin_qpos origin_pelvis origin_pelvis_rotation "
    "previous_acceleration origin_foot_yaw previous_foot_yaw perturb_sign metrics")
BaselineState = namedtuple("BaselineState", "data stance reference rate stamina source assigned goals moving admitted "
    "done failure success ticks ready_ticks support_ticks previous_action filtered_acceleration fatigue_updates work reward elapsed "
    "operational_abort obs")


class FakeBaselineEnv(FakeEnv):
    """CPU-only stand-in for Stage1's cold reset, fresh solves and own metrics."""
    observation_size, active_actions, root_body = 459, 2, 1
    effector_geoms = np.arange(4)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.task_goal, self.active_actions = "stage1_posture", 2
        n = self.nworld
        self._bank_equalities = np.ones((len(self.starts), 2), bool)
        self._bank_feedforward = np.arange(len(self.starts) * 25).reshape(-1, 25).astype(float)
        self._bank_contacts = np.tile([0, 2, 1, 3], (len(self.starts), 1))
        self._blank_data = BaselineData(np.zeros((n, 32)), np.zeros((n, 31)), np.zeros((n, 25)),
            np.zeros((n, 2), bool), np.full((n, 1), 42.), np.zeros((n, 31)), np.zeros((n, 5, 6)))
        self.prep_valid = [False] * len(self.starts)
        self.prep_report = dict(scope="unmatched_original_leg1_preparation", prep_valid=False)
        self.events, self.checked_stamina, self.reset_prepared = [], [], []
        self.contact_faults = {}
        self.posture_foot_points = np.full((len(self.starts), 2, 3), 71.)
        self.posture_foot_rotations = np.tile(np.eye(3), (len(self.starts), 2, 1, 1))

    def _endpoint(self, data):
        n = self.nworld
        position = np.zeros((n, 2, 3))
        position[:, self.root_body] = data.qpos[:, :3] + [0., 0., .1]
        angle = data.qpos[:, 7]
        rotation = np.zeros((n, 3, 3))
        rotation[:, 0, 0] = rotation[:, 1, 1] = np.cos(angle)
        rotation[:, 0, 1], rotation[:, 1, 0] = -np.sin(angle), np.sin(angle)
        rotation[:, 2, 2] = 1.
        body_rotation = np.repeat(rotation[:, None], 2, axis=1)
        foot_rotation = np.repeat(rotation[:, None], 4, axis=1)
        foot_position = np.repeat(position[:, self.root_body, None], 4, axis=1)
        foot_position[:, 2:] += np.array([[-.1, 0., -.6], [.1, 0., -.6]])
        return SimpleNamespace(qpos=data.qpos, qvel=data.qvel, xpos=position, xmat=body_rotation,
            geom_xpos=foot_position, geom_xmat=foot_rotation)

    def _metrics(self, endpoint):
        n = self.nworld
        feet = endpoint.geom_xmat[:, self.effector_geoms[2:]]
        yaw = np.arctan2(feet[..., 0, 1], feet[..., 1, 1])
        metrics = dict(intervals=np.zeros(n, int), duration_s=np.zeros(n), ready_s=np.zeros(n),
            episode_return=np.zeros(n), foot_yaw_min_rad=yaw.copy(), foot_yaw_max_rad=yaw.copy(),
            controller_cached_feedforward_Nm=np.zeros((n, 25)), controller_allocation_calls=np.zeros(n, int),
            controller_allocation_last_tick=np.full(n, -50, int))
        for epoch in ("initial", "final"):
            metrics[epoch + "_joint_position_rad"] = endpoint.qpos[:, 7:].copy()
            metrics[epoch + "_pelvis_position_m"] = endpoint.xpos[:, self.root_body].copy()
            metrics[epoch + "_pelvis_rotation"] = endpoint.xmat[:, self.root_body].copy()
            metrics[epoch + "_foot_position_m"] = endpoint.geom_xpos[:, 2:].copy()
            metrics[epoch + "_foot_rotation"] = endpoint.geom_xmat[:, 2:].copy()
        return metrics

    def _make_state(self, indices, keys, episodes, *, prepared):
        self.reset_prepared.append(prepared)
        q = self._bank_qpos[indices].copy()
        if prepared:
            q[:, 2] += 1.
        data = self._blank_data.replace(qpos=q, eq_active=self._bank_equalities[indices].copy(), time=np.zeros((self.nworld, 1)))
        endpoint = self._endpoint(data)
        metrics = self._metrics(endpoint)
        for name in ("desired_height_m", "selected_height_m"):
            metrics["posture_mapper_" + name] = self._bank_qpos[indices, 2].copy()
        for name in ("desired_elbow_rad", "selected_elbow_rad"):
            metrics["posture_mapper_" + name] = self._bank_qpos[indices, 7:9].mean(axis=1)
        metrics["posture_mapper_virtual_root_position_m"] = self._bank_qpos[indices, :3].copy()
        yaw = metrics["foot_yaw_min_rad"]
        local = BaselineLocal(indices.copy(), keys, episodes, q.copy(), endpoint.xpos[:, self.root_body],
            endpoint.xmat[:, self.root_body], np.zeros((self.nworld, 25)), yaw, yaw, np.ones(self.nworld), metrics)
        z, zi, zb = np.zeros(self.nworld), np.zeros(self.nworld, int), np.zeros(self.nworld, bool)
        source = self._bank_contacts[indices].copy()
        return BaselineState(data, local, self._bank_qpos[indices, 7:].copy(), np.zeros((self.nworld, 25)),
            np.ones((self.nworld, 2)), source, source, source, np.full(self.nworld, -1, int), zb, zb, zi, zb,
            zi, zi, np.zeros((self.nworld, 4), int), np.zeros((self.nworld, 26)), np.zeros((self.nworld, 25)),
            zi, z, z, z, zb, np.zeros((self.nworld, 459)))

    def forward(self, data):
        self.events.append("forward")
        return self._endpoint(data)

    def measure(self, endpoint, source, goals, moving):
        epoch = len(self.events) // 2
        self.events.append("measure")
        sample = SimpleNamespace(hand_rows=np.full((self.nworld, 2), 3), hand_hold=source[:, :2].copy(),
            hand_active=np.ones((self.nworld, 2), int), hand_load=np.full((self.nworld, 2), 10.),
            foot_force=np.full((self.nworld, 2), 100.), foot_slip=np.zeros((self.nworld, 2)), bad_contact=np.zeros(self.nworld, bool),
            overflow=np.zeros(self.nworld, bool))
        for field, world, value in self.contact_faults.get(epoch, []):
            getattr(sample, field)[world] = value
        return sample

    def _contact_valid(self, sample, source, stamina):
        self.checked_stamina.append(stamina.copy())
        return (np.all((sample.hand_rows == 3) & (sample.hand_active == 1) & (sample.hand_hold == source[:, :2])
            & np.isfinite(sample.hand_load) & (sample.hand_load <= 100. * stamina), axis=1)
            & np.all((sample.foot_force > 5.) & np.isfinite(sample.foot_force)
                & (sample.foot_slip <= .01) & np.isfinite(sample.foot_slip), axis=1)
            & ~sample.bad_contact & ~sample.overflow)

    def _stable(self, endpoint):
        return ((np.linalg.norm(endpoint.qvel[:, :3], axis=1) <= .02)
            & (np.linalg.norm(endpoint.qvel[:, 3:6], axis=1) <= .05) & (np.max(np.abs(endpoint.qvel[:, 6:]), axis=1) <= .1))

    def _observe(self, state, endpoint, sample):
        values = np.concatenate((endpoint.qpos, endpoint.qvel, state.reference, state.rate, state.stamina), axis=1)
        obs = np.zeros((self.nworld, 459))
        obs[:, :values.shape[1]] = values
        return state._replace(obs=obs)

    def summarize(self, state):
        return dict(start_id=[self.starts[int(i)]["id"] for i in state.stance.start_index],
            physical_valid=np.asarray(state.success & (state.failure == 0)).tolist(),
            failure=state.failure.tolist(), done=state.done.tolist(),
            actual_duration_s=(state.ticks * .002).tolist(),
            **{k: np.asarray(v).tolist() for k, v in state.stance.metrics.items()})

    def step(self, *args):
        raise AssertionError("Initialization must not integrate or project an in-run state")


class Stage2WorkerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.supervisor = Supervisor(self.root)
        self.output = self.root / "current"
        self.output.mkdir()
        self.enterContext(patch("builtins.__import__", side_effect=forbidden_engines))
        self.writes = {}
        def write(path, value, **kwargs):
            self.writes[str(Path(path))] = deepcopy(value)
            with Path(path).open("x") as stream:
                json.dump(value, stream, allow_nan=False)
        self.enterContext(patch.object(w, "_write", side_effect=write))
        self.enterContext(patch.object(w, "_device", side_effect=AssertionError("Backend boundary crossed")))

    def test_module_import_is_backend_free(self):
        module = importlib.util.module_from_spec(SPEC)
        SPEC.loader.exec_module(module)
        self.assertEqual(set(module.OPERATIONS), {"author", "export", "validate", "train", "evaluate", "native", "select", "video"})

    def common_initial(self, env):
        indices = np.array([2, 2, 0, 0, 1, 1], np.int32)
        q = env._bank_qpos[indices].copy()
        q[:, :3] += [.003, -.002, -.004]
        q[:, 7:] += .02
        common = dict(qpos=q, qvel=np.full((6, 31), .001), ctrl=np.tile(np.linspace(-.2, .2, 25), (6, 1)),
            eq_active=env._bank_equalities[indices].copy(), stamina=np.tile([.93, .87], (6, 1)),
            start_index=indices, start_ids=[env.starts[int(i)]["id"] for i in indices],
            ticks=np.zeros(6, int), source_preparation_valid=np.ones(6, bool),
            stage2_metrics=dict(redistribution_window_s=np.full(6, 99.)))
        common["initial_state_sha256"] = w._initial_state_sha256(common)
        return common

    def test_matched_stage1_initial_uses_common_physics_but_keeps_cold_reference_and_original_cache(self):
        env = FakeBaselineEnv()
        common = self.common_initial(env)
        original = deepcopy(common)
        cold_bank, cold_foot_points = env._bank_qpos.copy(), env.posture_foot_points.copy()
        state, proof = w._matched_stage1_initial(SimpleNamespace(jax=FakeJax, jp=np), env, common, 19)
        self.assertEqual(env.reset_prepared, [False])
        for field in ("qpos", "qvel", "ctrl", "eq_active"):
            np.testing.assert_array_equal(getattr(state.data, field), common[field])
            np.testing.assert_array_equal(common[field], original[field])
        np.testing.assert_array_equal(state.stamina, common["stamina"])
        np.testing.assert_array_equal(state.stance.start_index, common["start_index"])
        np.testing.assert_array_equal(state.reference, cold_bank[common["start_index"], 7:])
        self.assertFalse(np.array_equal(state.reference, common["qpos"][:, 7:]))
        np.testing.assert_array_equal(state.rate, np.zeros((6, 25)))
        np.testing.assert_array_equal(state.stance.metrics["controller_cached_feedforward_Nm"], env._bank_feedforward[common["start_index"]])
        np.testing.assert_array_equal(env._bank_qpos, cold_bank)
        np.testing.assert_array_equal(env.posture_foot_points, cold_foot_points)
        np.testing.assert_array_equal(state.data.qfrc_applied, env._blank_data.qfrc_applied)
        np.testing.assert_array_equal(state.data.xfrc_applied, env._blank_data.xfrc_applied)
        self.assertTrue(np.all(state.admitted))
        self.assertFalse(np.any(state.done))
        self.assertEqual(proof["initial_state_scope"], w.MATCHED_INITIAL_SCOPE)
        self.assertEqual(proof["common_initial_state_sha256"], common["initial_state_sha256"])
        self.assertEqual(proof["initialization_integration_intervals"], 0)
        self.assertTrue(all(proof["applied_four_support_valid"]))
        self.assertTrue(all(proof["endpoint_four_support_valid"]))
        self.assertTrue(all(all(r == 3 for r in row) for row in proof["applied_hands"]["rows"]))
        self.assertEqual(env.events, ["forward", "measure", "forward", "measure"])
        self.assertTrue(all(np.array_equal(value, common["stamina"]) for value in env.checked_stamina))

    def test_matched_stage1_origins_metrics_and_observation_are_fresh_in_its_own_schema(self):
        env = FakeBaselineEnv()
        common = self.common_initial(env)
        state, _ = w._matched_stage1_initial(SimpleNamespace(jax=FakeJax, jp=np), env, common, 0)
        endpoint = env._endpoint(state.data)
        local, metrics = state.stance, state.stance.metrics
        np.testing.assert_array_equal(local.origin_qpos, common["qpos"])
        np.testing.assert_array_equal(local.origin_pelvis, endpoint.xpos[:, env.root_body])
        np.testing.assert_array_equal(local.origin_pelvis_rotation, endpoint.xmat[:, env.root_body])
        feet = endpoint.geom_xmat[:, 2:]
        yaw = np.arctan2(feet[..., 0, 1], feet[..., 1, 1])
        np.testing.assert_array_equal(local.origin_foot_yaw, yaw)
        np.testing.assert_array_equal(local.previous_foot_yaw, yaw)
        for epoch in ("initial", "final"):
            np.testing.assert_array_equal(metrics[epoch + "_foot_position_m"], endpoint.geom_xpos[:, 2:])
            np.testing.assert_array_equal(metrics[epoch + "_foot_rotation"], feet)
            np.testing.assert_array_equal(metrics[epoch + "_joint_position_rad"], common["qpos"][:, 7:])
        np.testing.assert_array_equal(metrics["posture_mapper_selected_height_m"], env._bank_qpos[common["start_index"], 2])
        np.testing.assert_array_equal(metrics["posture_mapper_virtual_root_position_m"], env._bank_qpos[common["start_index"], :3])
        self.assertNotIn("redistribution_window_s", metrics)
        for field in ("ticks", "ready_ticks", "support_ticks", "fatigue_updates", "work", "reward", "elapsed", "previous_action", "filtered_acceleration"):
            self.assertFalse(np.any(getattr(state, field)), field)
        for name in ("intervals", "duration_s", "ready_s", "episode_return", "controller_allocation_calls"):
            self.assertFalse(np.any(metrics[name]), name)
        np.testing.assert_array_equal(state.data.time, np.zeros((6, 1)))
        self.assertEqual(state.obs.shape, (6, 459))
        np.testing.assert_array_equal(state.obs[:, :32], common["qpos"])
        np.testing.assert_array_equal(state.obs[:, 63:88], state.reference)

    def test_matched_stage1_requires_both_fresh_four_support_checks_and_original_grip_identity(self):
        for epoch, field, value in ((0, "foot_force", [5., 100.]), (1, "hand_rows", [2, 3]),
                (0, "hand_hold", [2, 0]), (1, "hand_active", [0, 1]), (1, "hand_load", [100., 10.]),
                (1, "foot_slip", [.0101, 0.]), (0, "bad_contact", True)):
            with self.subTest(epoch=epoch, field=field):
                env = FakeBaselineEnv()
                env.contact_faults[epoch] = [(field, 0, value)]
                state, proof = w._matched_stage1_initial(SimpleNamespace(jax=FakeJax, jp=np), env, self.common_initial(env), 0)
                self.assertFalse(proof["admitted"][0])
                self.assertTrue(all(proof["admitted"][1:]))
                self.assertTrue(state.done[0])
                self.assertEqual(state.failure[0], 13)
        env = FakeBaselineEnv()
        common = self.common_initial(env)
        common["eq_active"][0, 0] = False
        common["initial_state_sha256"] = w._initial_state_sha256(common)
        state, proof = w._matched_stage1_initial(SimpleNamespace(jax=FakeJax, jp=np), env, common, 0)
        self.assertFalse(proof["equality_identity_valid"][0])
        self.assertFalse(state.admitted[0])

    def test_matched_stage1_rejects_unstable_or_unqualified_common_sources_without_repair(self):
        env = FakeBaselineEnv()
        common = self.common_initial(env)
        common["qvel"][0, 0] = .021
        common["source_preparation_valid"][1] = False
        common["initial_state_sha256"] = w._initial_state_sha256(common)
        state, proof = w._matched_stage1_initial(SimpleNamespace(jax=FakeJax, jp=np), env, common, 0)
        self.assertFalse(proof["admitted"][0])
        self.assertFalse(proof["admitted"][1])
        self.assertTrue(all(proof["admitted"][2:]))
        np.testing.assert_array_equal(state.data.qvel, common["qvel"])

    def test_matched_stage1_refuses_in_run_snapshots_changed_hash_or_wrong_source_order(self):
        for change in (lambda r: r["ticks"].__setitem__(0, 1),
                lambda r: r["ctrl"].__setitem__((0, 0), .1),
                lambda r: r["start_ids"].__setitem__(0, "wrong")):
            env = FakeBaselineEnv()
            common = self.common_initial(env)
            change(common)
            with self.assertRaises(ValueError):
                w._matched_stage1_initial(SimpleNamespace(jax=FakeJax, jp=np), env, common, 0)
            self.assertEqual(env.events, [])
            self.assertEqual(env.reset_prepared, [])
        tree = ast.parse((ROOT / "scripts/stage2_worker.py").read_text())
        for name in ("evaluate", "train"):
            function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
            self.assertFalse(any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "_matched_stage1_initial" for node in ast.walk(function)))

    def test_matched_initialization_overflow_is_operational_not_a_policy_failure(self):
        env = FakeBaselineEnv()
        env.contact_faults[1] = [("overflow", 0, True)]
        with self.assertRaises(RuntimeError):
            w._matched_stage1_initial(SimpleNamespace(jax=FakeJax, jp=np), env, self.common_initial(env), 0)

    def test_failed_initial_admission_is_frozen_and_reported_without_policy_or_physics_calls(self):
        env = FakeBaselineEnv()
        env.contact_faults[0] = [("hand_rows", slice(None), [2, 3])]
        b = SimpleNamespace(jax=FakeJax, jp=np)
        initial, proof = w._matched_stage1_initial(b, env, self.common_initial(env), 0)
        def policy(state):
            raise AssertionError("An inadmissible initial state must not call the actor")
        budget = Budget()
        with patch.dict(sys.modules, {"scripts.rest_worker": SimpleNamespace(headroom=lambda *args: True)}):
            rows, trace, status = w.evaluate(env, initial, policy, budget, self.output, "failed-stage1", backend=b)
        self.assertFalse(any(proof["admitted"]))
        self.assertEqual(status["status"], "PHYSICAL_TERMINAL")
        self.assertEqual(status["actual_inner_steps"], 0)
        self.assertEqual(budget.actual["policy_decisions"], 0)
        self.assertTrue(all(row["failure"] == 13 and not row["physical_valid"] for row in rows))
        self.assertEqual(len(trace["qpos"]), 1)

    def test_column_summary_preserves_nested_per_world_metrics(self):
        env = FakeEnv()
        result = w.column_metrics(env, env.initial())
        self.assertEqual(len(result), 6)
        self.assertEqual([r["target_foot"] for r in result], list(w.FEET) * 3)
        self.assertIsInstance(result[0]["unload_window"], dict)
        self.assertEqual(result[2]["start_id"], "b")
        env.summarize = lambda s: dict(wrong=[1])
        with self.assertRaises(ValueError):
            w.column_metrics(env, None)

    def test_unloading_is_measured_not_intent_or_stability(self):
        row = physical_row()
        self.assertTrue(w.unload_success(row))
        for changes in (dict(failure=14), dict(actual_duration_s=9.9), dict(target_force_initial_N=0.),
                dict(target_force_initial_N=None), dict(target_force_initial_N=float("nan")),
                dict(stable_s=8.9), dict(valid_contact_s=9.98), dict(readiness_s=.49),
                dict(operational_abort=True), dict(torque_measurement_valid=False)):
            self.assertFalse(w.unload_success(row | changes), changes)
        for key, value in (('duration_s', .49), ('gap_min_m', .0002), ('normal_force_max_N', 1.01),
                ('resultant_force_max_N', 1.01), ('assembled_contacts_max', 1), ('both_epochs_measured', False)):
            self.assertFalse(w.unload_success(row | dict(unload_window=row["unload_window"] | {key: value})))

    def test_native_float32_duration_drift_is_not_a_truncated_horizon(self):
        self.assertTrue(w.unload_success(physical_row(duration_s=9.99964, valid_contact_s=9.99964)))
        self.assertFalse(w.unload_success(physical_row(duration_s=9.99, actual_duration_s=9.99)))

    def test_partial_is_not_an_unload_and_requires_full_stable_horizon(self):
        row = physical_row(failure=14, success=False, target_force_reduction_fraction=.5)
        self.assertTrue(w.partial_success(row))
        self.assertFalse(w.unload_success(row))
        self.assertFalse(w.partial_success(row | dict(duration_s=4.)))
        self.assertFalse(w.partial_success(row | dict(target_force_reduction_fraction=.49)))
        self.assertFalse(w.partial_success(row | dict(valid_contact_s=5.)))

    def test_redistribution_requires_fresh_task_window_actual_forces_and_both_valid_epochs(self):
        row = redistribution_row()
        self.assertTrue(w.redistribution_success(row))
        self.assertFalse(w.unload_success(row))
        self.assertTrue(w.redistribution_success(row | dict(target_force_applied_N=40., target_force_endpoint_N=40.,
            redistribution_window_s=.5)))
        for changes in (dict(task_goal="unload"), dict(failure=14), dict(success=False), dict(actual_duration_s=5.27),
                dict(stable_s=8.9), dict(valid_contact_s=9.98), dict(redistribution_window_s=None),
                dict(redistribution_window_s=.499), dict(redistribution_window_s=10.1),
                dict(target_force_initial_N=5.), dict(target_force_initial_N=None),
                dict(target_force_applied_N=40.001), dict(target_force_endpoint_N=40.001),
                dict(target_force_applied_N=-1.), dict(target_force_endpoint_N=None),
                dict(target_force_endpoint_N=float("nan")), dict(applied_contact_valid=False),
                dict(endpoint_contact_valid=False), dict(readiness_contract="weight_shift_three_support_v1")):
            with self.subTest(changes=changes):
                self.assertFalse(w.redistribution_success(row | changes))
        legacy = row | dict(failure=14, success=False)
        self.assertTrue(w.partial_success(legacy))
        self.assertFalse(w.redistribution_success(legacy))

    def test_redistribution_is_not_contact_free_unloading_even_with_inherited_window_fields(self):
        row = redistribution_row(unload_window=physical_row()["unload_window"])
        self.assertTrue(w.task_success(row, "redistribution"))
        self.assertFalse(w.task_success(row, "unload"))

    def test_task_selection_uses_qualification_for_learning_and_explicit_clearance_for_probes(self):
        calls = []
        def factory(*args, **kwargs):
            calls.append(kwargs)
            return kwargs
        b = SimpleNamespace(Env=factory, fixture=lambda *args: None)
        w._env(b, config(), bank_document())
        self.assertEqual(calls[-1]["task_goal"], "redistribution")
        w._env(b, config(clearance_m=.005), bank_document())
        self.assertEqual(calls[-1]["task_goal"], "unload")
        w._env(b, config("train", clearance_m=.005), qualified_bank(task_goal="redistribution"), split="train")
        self.assertEqual(calls[-1]["task_goal"], "redistribution")
        self.assertEqual(calls[-1]["split"], "train")
        w._env(b, config("evaluate"), qualified_bank(task_goal="unload"))
        self.assertEqual(calls[-1]["task_goal"], "unload")

    def test_redistribution_positive_controller_has_no_clearance_authority(self):
        env = FakeEnv(task_goal="redistribution")
        state = env.initial()
        metrics = dict(state.stance.metrics, clearance_command_m=np.full(6, .006),
            target_force_applied_N=np.zeros(6), target_force_endpoint_N=np.zeros(6),
            three_support_ready=np.ones(6, bool), target_contacts_applied=np.zeros(6), target_contacts_endpoint=np.zeros(6))
        state = state._replace(stance=state.stance._replace(metrics=metrics))
        policy = w._goal_policy(SimpleNamespace(jp=np), env, np.tile([.03, .4, .005], (6, 1)))
        np.testing.assert_array_equal(policy(state)[:, 2:], np.zeros((6, 24)))

    def test_partial_training_admission_needs_one_training_maneuver_not_all_positive_starts(self):
        bank = qualified_bank(task_goal="redistribution")
        for start_id in ("b", "h"):
            bank["stage2_qualification"]["qualifications"][start_id]["partial_controls"] = {}
        w.training_admission(bank, bank["stage2_qualification"])
        for mutate in (lambda b: b["stage2_qualification"]["qualifications"]["a"]["partial_controls"].pop("RIGHT_FOOT"),
                lambda b: b["stage2_qualification"]["qualifications"]["a"]["partial_controls"]["LEFT_FOOT"]["evidence"][0].update(failure=14),
                lambda b: b["stage2_qualification"]["qualifications"]["b"]["source_evidence"][0].update(valid_contact_s=3.),
                lambda b: b["stage2_qualification"].update(unload_gate=True),
                lambda b: b["starts"][2].update(split="train"),
                lambda b: (b["starts"][1].update(split="heldout"), b["starts"][2].update(split="train")),
                lambda b: b["stage2_qualification"].update(source_rejected_start_ids=["b"])):
            changed = deepcopy(bank)
            mutate(changed)
            with self.assertRaises(ValueError):
                w.training_admission(changed, changed["stage2_qualification"])
        only_heldout = qualified_bank(task_goal="redistribution")
        for start_id in ("a", "b"):
            only_heldout["stage2_qualification"]["qualifications"][start_id]["partial_controls"] = {}
        with self.assertRaises(ValueError):
            w.training_admission(only_heldout, only_heldout["stage2_qualification"])

    def test_competence_counts_all_failures_under_task_specific_names(self):
        rows = [redistribution_row(foot=foot, repeat=i, world=j, failure=13 if i < 2 else 0)
            for i in range(10) for j, foot in enumerate(w.FEET)]
        result = w.competence(rows, "redistribution")
        for foot in w.FEET:
            self.assertEqual(result[foot], dict(episodes=10, valid_redistribution_rate=.8))
            self.assertNotIn("valid_unload_rate", result[foot])
        with self.assertRaises(ValueError):
            w.competence(rows + rows[:1], "redistribution")

    def test_four_point_source_keeps_target_foot_classification(self):
        self.assertTrue(w.four_point_hold(physical_row(failure=14, success=False)))
        for key, value in (("foot_load_applied_min_N", [0., 30.]),
                ("foot_load_endpoint_min_N", [30., 5.]), ("foot_slip_max_m_s", [0., .011]), ("bad_contact_s", .002)):
            self.assertFalse(w.four_point_hold(physical_row(**{key: value})))

    def test_bounded_constant_grid_and_vectorized_rate_signs(self):
        grid = w.control_grid(config())
        self.assertEqual(grid, [(.03, .4, 0.)])
        goals = np.array([[.06, 0., .005], [-.06, 0., .005]])
        actions = w.goal_rates(np.tile([0., 1., 0.], (2, 1)), goals)
        np.testing.assert_array_equal(actions, [[1., 1., 1.], [-1., 1., 1.]])
        np.testing.assert_array_equal(w.goal_rates(goals, goals), np.zeros((2, 3)))
        self.assertEqual(len(w.control_grid(config(candidate=27))), 1)
        self.assertEqual(w.control_grid(config(lateral_m=.04, support_fraction=0., clearance_m=.005)), [(.04, 0., .005)])
        self.assertEqual(w.control_grid(config(lateral_m=-.08, support_fraction=.5)), [(.08, .5, 0.)])
        for changes in (dict(candidate=28), dict(lateral_m=.11), dict(clearance_m=.02)):
            with self.assertRaises(ValueError):
                w.control_grid(config(**changes))

    def test_positive_clearance_requires_both_force_epochs_and_three_support_ready(self):
        env = FakeEnv(nworld=8)
        state = env.initial()
        metrics = dict(state.stance.metrics,
            target_force_applied_N=np.array([9., 10., 10.001, 0., 12., np.nan, -np.inf, 0.]),
            target_force_endpoint_N=np.array([10., 10., 0., 9., 0., 1., -np.inf, 0.]),
            three_support_ready=np.array([True, True, True, False, True, True, True, True]))
        state = state._replace(stance=state.stance._replace(metrics=metrics))
        goals = np.tile([.04, 0., .005], (8, 1))
        goals[1::2, 0] *= -1.
        policy = w._goal_policy(SimpleNamespace(jp=np), env, goals)
        actions = policy(state)
        np.testing.assert_allclose(actions[:, 2], [.2, .2, 0., 0., 0., 0., 0., .2])
        expected = w.goal_rates(np.tile([0., 1., 0.], (8, 1)), goals)
        np.testing.assert_array_equal(actions[:, 0], expected[:, 0])
        np.testing.assert_array_equal(actions[:, 1], np.zeros(8))
        np.testing.assert_array_equal(actions[:, 3:], np.zeros((8, 23)))
        self.assertTrue(np.isfinite(actions).all())
        metrics = dict(metrics, target_contacts_applied=np.zeros(8, int), target_contacts_endpoint=np.zeros(8, int))
        state = state._replace(stance=state.stance._replace(metrics=metrics))
        np.testing.assert_array_equal(policy(state)[:, 2], [1., 1., 0., 0., 0., 0., 0., 1.])

    def test_positive_clearance_gate_allows_retraction_and_rechecks_actual_measurements(self):
        env = FakeEnv()
        state = env.initial()
        goals = np.tile([.04, 0., .005], (6, 1))
        policy = w._goal_policy(SimpleNamespace(jp=np), env, goals)
        np.testing.assert_array_equal(policy(state)[:, 2], np.zeros(6))
        metrics = dict(state.stance.metrics, target_force_applied_N=np.full(6, 10.),
            target_force_endpoint_N=np.full(6, 10.), three_support_ready=np.ones(6, bool))
        state = state._replace(stance=state.stance._replace(metrics=metrics))
        np.testing.assert_allclose(policy(state)[:, 2], np.full(6, .2))
        metrics = dict(metrics, target_force_endpoint_N=np.full(6, 11.), clearance_command_m=np.full(6, .006))
        state = state._replace(stance=state.stance._replace(metrics=metrics))
        np.testing.assert_allclose(policy(state)[:, 2], -.5)

    def test_support_unloading_requires_actual_per_start_shift_readiness_and_settled_reference(self):
        env = FakeEnv(nworld=8)
        state = env.initial()
        goals = np.tile([.04, 0., .005], (8, 1))
        goals[1::2, 0] *= -1.
        cold = env._bank_qpos[state.stance.start_index, 0].copy()
        state.data.qpos[:, 0] = cold + goals[:, 0] + np.array([0., .009999, .010001, -.009999, -.010001, 0., 0., 0.])
        state.rate[0, 24] = .03
        state.rate[1, 0] = -.029999
        state.rate[6, 24] = -.030001
        state.rate[7, 12] = -.03
        metrics = dict(state.stance.metrics, three_support_ready=np.array([True] * 5 + [False, True, True]))
        state = state._replace(stance=state.stance._replace(metrics=metrics))
        actions = w._goal_policy(SimpleNamespace(jp=np), env, goals)(state)
        np.testing.assert_array_equal(actions[:, 1], [1., 1., 0., 1., 0., 0., 0., 1.])
        np.testing.assert_array_equal(actions[:, 0], np.tile([1., -1.], 4))
        np.testing.assert_array_equal(actions[:, 2:], np.zeros((8, 24)))
        np.testing.assert_array_equal(env._bank_qpos[state.stance.start_index, 0], cold)

    def test_support_unload_position_boundary_is_inclusive_in_both_directions(self):
        env = FakeEnv()
        env._bank_qpos[:, 0] = 0.
        state = env.initial()
        state.data.qpos[:, 0] = [.01, -.01, .010001, -.010001, 0., 0.]
        metrics = dict(state.stance.metrics, three_support_ready=np.ones(6, bool))
        state = state._replace(stance=state.stance._replace(metrics=metrics))
        goals = np.tile([0., 0., 0.], (6, 1))
        actions = w._goal_policy(SimpleNamespace(jp=np), env, goals)(state)
        np.testing.assert_array_equal(actions[:, 1], [1., 1., 0., 0., 1., 1.])

    def test_shift_settle_feedback_is_not_command_tracking_or_a_clock_schedule(self):
        env = FakeEnv()
        state = env.initial()
        goals = np.tile([.04, 0., .005], (6, 1))
        goals[1::2, 0] *= -1.
        metrics = dict(state.stance.metrics, lateral_command_m=goals[:, 0].copy(), three_support_ready=np.ones(6, bool))
        state = state._replace(stance=state.stance._replace(metrics=metrics))
        policy = w._goal_policy(SimpleNamespace(jp=np), env, goals)
        np.testing.assert_array_equal(policy(state)[:, 1], np.zeros(6))
        state = state._replace(ticks=np.full(6, 100000))
        np.testing.assert_array_equal(policy(state)[:, 1], np.zeros(6))
        state.data.qpos[:, 0] = env._bank_qpos[state.stance.start_index, 0] + goals[:, 0]
        state = state._replace(rate=np.full((6, 25), .030001))
        np.testing.assert_array_equal(policy(state)[:, 1], np.zeros(6))
        state = state._replace(rate=np.zeros((6, 25)))
        np.testing.assert_array_equal(policy(state)[:, 1], np.ones(6))
        state.data.qpos[:, 0] += .02
        np.testing.assert_array_equal(policy(state)[:, 1], np.zeros(6))

    def test_support_reloading_and_clearance_retraction_remain_allowed_when_unsettled(self):
        env = FakeEnv()
        state = env.initial()
        metrics = dict(state.stance.metrics, clearance_command_m=np.full(6, .006))
        state = state._replace(support_fraction=np.zeros(6), rate=np.full((6, 25), -.2),
            stance=state.stance._replace(metrics=metrics))
        goals = np.tile([.04, 1., 0.], (6, 1))
        actions = w._goal_policy(SimpleNamespace(jp=np), env, goals)(state)
        np.testing.assert_array_equal(actions[:, 1:3], -np.ones((6, 2)))

    def test_nonfinite_root_or_reference_measurements_block_positive_support_rate(self):
        for field in ("actual_root_x", "cold_root_x", "reference_rate"):
            for value in (np.nan, np.inf, -np.inf):
                with self.subTest(field=field, value=value):
                    env = FakeEnv()
                    state = env.initial()
                    goals = np.tile([.04, 0., 0.], (6, 1))
                    state.data.qpos[:, 0] = env._bank_qpos[state.stance.start_index, 0] + goals[:, 0]
                    metrics = dict(state.stance.metrics, three_support_ready=np.ones(6, bool))
                    state = state._replace(stance=state.stance._replace(metrics=metrics))
                    if field == "actual_root_x":
                        state.data.qpos[0, 0] = value
                    elif field == "cold_root_x":
                        env._bank_qpos[0, 0] = value
                    else:
                        state.rate[0, 24] = value
                    actions = w._goal_policy(SimpleNamespace(jp=np), env, goals)(state)
                    self.assertEqual(actions[0, 1], 0.)
                    self.assertTrue(np.isfinite(actions).all())

    def test_lifting_also_requires_low_finite_reference_rate(self):
        env = FakeEnv()
        state = env.initial()
        metrics = dict(state.stance.metrics, target_force_applied_N=np.full(6, 10.),
            target_force_endpoint_N=np.full(6, 10.), three_support_ready=np.ones(6, bool))
        state.rate[:, 24] = [.030001, -.030001, np.nan, np.inf, .03, -.03]
        state = state._replace(stance=state.stance._replace(metrics=metrics))
        actions = w._goal_policy(SimpleNamespace(jp=np), env, np.tile([.04, 0., .005], (6, 1)))(state)
        np.testing.assert_allclose(actions[:, 2], [0., 0., 0., 0., .2, .2])
        self.assertTrue(np.isfinite(actions).all())

    def test_loaded_release_cap_uses_both_epochs_and_restores_full_rate_only_when_both_absent(self):
        env = FakeEnv()
        state = env.initial()
        metrics = dict(state.stance.metrics, target_force_applied_N=np.full(6, 10.),
            target_force_endpoint_N=np.full(6, 10.), three_support_ready=np.ones(6, bool),
            target_contacts_applied=np.array([0, 1, 0, 1, 3, 0]),
            target_contacts_endpoint=np.array([0, 0, 2, 1, 0, 0]))
        state = state._replace(stance=state.stance._replace(metrics=metrics))
        policy = w._goal_policy(SimpleNamespace(jp=np), env, np.tile([.04, 0., .005], (6, 1)))
        np.testing.assert_allclose(policy(state)[:, 2], [1., .2, .2, .2, .2, 1.])
        metrics = dict(metrics, target_contacts_applied=np.zeros(6, int), target_contacts_endpoint=np.zeros(6, int))
        state = state._replace(stance=state.stance._replace(metrics=metrics))
        np.testing.assert_array_equal(policy(state)[:, 2], np.ones(6))
        metrics = dict(metrics, target_contacts_applied=np.ones(6, int))
        state = state._replace(stance=state.stance._replace(metrics=metrics))
        np.testing.assert_allclose(policy(state)[:, 2], np.full(6, .2))

    def test_loaded_release_is_a_rate_cap_not_a_multiplier_or_a_fixed_release_rate(self):
        env = FakeEnv()
        state = env.initial()
        metrics = dict(state.stance.metrics, target_force_applied_N=np.full(6, 5.),
            target_force_endpoint_N=np.full(6, 5.), three_support_ready=np.ones(6, bool))
        state = state._replace(stance=state.stance._replace(metrics=metrics))
        goals = np.tile([.04, 0., 0.], (6, 1))
        goals[:, 2] = [0., .0002, .0004, .000400002, .002, .0000002]
        actions = w._goal_policy(SimpleNamespace(jp=np), env, goals)(state)
        np.testing.assert_allclose(actions[:, 2], [0., .1, .2, .2, .2, .0001])

    def test_missing_nullable_or_invalid_contact_epoch_blocks_positive_clearance(self):
        for field in ("target_contacts_applied", "target_contacts_endpoint"):
            for case in ("missing", "null", "nullable_list", "nullable_array", "nan", "inf", "negative_inf", "negative", "fractional"):
                with self.subTest(field=field, case=case):
                    env = FakeEnv()
                    state = env.initial()
                    metrics = dict(state.stance.metrics, target_force_applied_N=np.full(6, 5.),
                        target_force_endpoint_N=np.full(6, 5.), three_support_ready=np.ones(6, bool),
                        target_contacts_applied=np.zeros(6, int), target_contacts_endpoint=np.zeros(6, int))
                    if case == "missing":
                        metrics.pop(field)
                    else:
                        metrics[field] = dict(null=None, nullable_list=[None, 0, 0, 0, 0, 0],
                            nullable_array=np.array([None, 0, 0, 0, 0, 0], dtype=object), nan=np.nan,
                            inf=np.inf, negative_inf=-np.inf, negative=-1, fractional=.5)[case]
                    state = state._replace(stance=state.stance._replace(metrics=metrics))
                    actions = w._goal_policy(SimpleNamespace(jp=np), env, np.tile([.04, 0., .005], (6, 1)))(state)
                    self.assertEqual(actions[0, 2], 0.)
                    self.assertTrue(np.isfinite(actions).all())
                    if case.startswith("nullable_"):
                        np.testing.assert_array_equal(actions[1:, 2], np.ones(5))
                    else:
                        np.testing.assert_array_equal(actions[:, 2], np.zeros(6))

    def test_invalid_counts_fail_closed_per_world_even_when_other_epoch_is_loaded(self):
        env = FakeEnv()
        state = env.initial()
        metrics = dict(state.stance.metrics, target_force_applied_N=np.full(6, 5.),
            target_force_endpoint_N=np.full(6, 5.), three_support_ready=np.ones(6, bool),
            target_contacts_applied=np.array([0., np.nan, np.inf, -np.inf, -1., .5]),
            target_contacts_endpoint=np.ones(6, int))
        state = state._replace(stance=state.stance._replace(metrics=metrics))
        actions = w._goal_policy(SimpleNamespace(jp=np), env, np.tile([.04, 0., .005], (6, 1)))(state)
        np.testing.assert_allclose(actions[:, 2], [.2, 0., 0., 0., 0., 0.])

    def test_retraction_is_not_capped_by_loaded_absent_or_unknown_contacts(self):
        env = FakeEnv()
        state = env.initial()
        metrics = dict(state.stance.metrics, target_force_applied_N=np.array([5., 5., 5., 11., 5., 5.]),
            target_force_endpoint_N=np.full(6, 5.), three_support_ready=np.array([True] * 4 + [False, True]),
            clearance_command_m=np.full(6, .006), target_contacts_applied=[0, 1, None, 1, 0, 1],
            target_contacts_endpoint=np.array([0., 0., 0., 1., 0., np.nan]))
        state.rate[5, 24] = .030001
        state = state._replace(stance=state.stance._replace(metrics=metrics))
        actions = w._goal_policy(SimpleNamespace(jp=np), env, np.tile([.04, 0., .005], (6, 1)))(state)
        np.testing.assert_allclose(actions[:, 2], np.full(6, -.5))

    def test_gradual_release_descriptor_is_versioned_and_does_not_change_physical_limits_or_ppo(self):
        descriptor = w.POSITIVE_CONTROL_POLICY
        self.assertEqual(descriptor["id"], "stage2_shift_settle_unload_positive_control_v3")
        self.assertEqual(descriptor["revision"], 3)
        gate = descriptor["clearance_gate"]
        self.assertEqual(gate["loaded_release_rate_fraction"], .2)
        self.assertTrue(gate["until_both_epochs_contact_absence"])
        self.assertEqual(gate["assembled_contact_counts"], ["target_contacts_applied", "target_contacts_endpoint"])
        self.assertEqual(gate["invalid_contact_counts_positive_rate_cap"], 0.)
        self.assertEqual(gate["target_force_max_N"], 10.)
        self.assertEqual(gate["reference_rate_max_abs_rad_s"], .03)
        self.assertFalse(descriptor["PPO_rates_constrained"])
        self.assertFalse(descriptor["clock_schedule"])
        self.assertFalse(descriptor["trajectory_replay"])

    def test_bank_requires_same_account_seal_hash_and_exact_geometry(self):
        bank = bank_document()
        producer = self.supervisor.producer("bank", "author", {"bank.json": bank})
        self.assertEqual(w.load_bank(config(), self.supervisor), bank)
        with self.assertRaises(ValueError):
            w.load_bank(config(layout_id="wide_stagger15"), self.supervisor)
        with self.assertRaises(ValueError):
            w.load_bank(config(), self.supervisor, validated=True)
        producer["state"] = "running"
        with self.assertRaises(ValueError):
            w.load_bank(config(), self.supervisor)
        producer["state"] = "succeeded"
        (Path(producer["output"]) / "bank.json").write_text("{}")
        with self.assertRaises(ValueError):
            w.load_bank(config(), self.supervisor)

    def test_bank_rejects_foreign_output_and_scene_relabeling(self):
        bank = bank_document()
        producer = self.supervisor.producer("bank", "author", {"bank.json": bank})
        producer["output"] = str(self.output)
        with self.assertRaises(ValueError):
            w.load_bank(config(), self.supervisor)
        changed = deepcopy(bank)
        changed["layout"]["scene"]["contact_regions"][0]["position"][0] += .1
        with self.assertRaises(ValueError):
            w._bank_identity(changed, config())

    def test_training_gate_rechecks_genuine_both_foot_evidence(self):
        bank = qualified_bank()
        w.training_admission(bank, bank["stage2_qualification"])
        for mutate in (lambda b: b["stage2_qualification"].update(training_gate=False),
                lambda b: b["stage2_qualification"].update(geometry_id="fake"),
                lambda b: b["stage2_qualification"]["qualifications"]["a"]["positive_controls"].pop("RIGHT_FOOT"),
                lambda b: b["stage2_qualification"]["qualifications"]["a"]["positive_controls"]["LEFT_FOOT"]["evidence"][0].update(failure=14),
                lambda b: b["starts"][0].update(physical_validated=False)):
            candidate = deepcopy(bank)
            mutate(candidate)
            with self.assertRaises(ValueError):
                w.training_admission(candidate, candidate["stage2_qualification"])

    def test_training_gate_blocks_before_backend(self):
        bank = qualified_bank()
        bank["stage2_qualification"]["training_gate"] = False
        self.supervisor.producer("bank", "validate", {"validated-bank.json": bank,
            "qualification.json": bank["stage2_qualification"]})
        with self.assertRaises(ValueError):
            w.train(config("train", updates=1), Budget(), self.output, self.supervisor)

    def test_test_layout_never_constructed_before_selection(self):
        bank = qualified_bank("test_compact15")
        self.supervisor.producer("bank", "validate", {"validated-bank.json": bank})
        c = config("evaluate", phase="test", layout_id="test_compact15", checkpoint_job="policy", checkpoint="checkpoint")
        with self.assertRaises(FileNotFoundError):
            w.gpu_evaluation(c, Budget(), self.output, self.supervisor)
        with self.assertRaises(ValueError):
            w.validate(c | dict(operation="validate", mode="gpu_validate"), Budget(), self.output, self.supervisor)

    def test_validation_can_diagnose_seen_training_geometry_but_never_test_geometry(self):
        w._split_guard(config("evaluate", phase="validation"), bank_document(), self.supervisor)
        with self.assertRaises(ValueError):
            w._split_guard(config("evaluate", phase="validation"), bank_document("test_compact15"), self.supervisor)

    def test_frozen_test_checkpoint_binding_and_training_lock(self):
        self.supervisor.producer("policy", "train", {"checkpoint/manifest.json": {}, "checkpoint/state.npz": b"state"})
        c = config("evaluate", phase="test", checkpoint_job="policy", checkpoint="checkpoint")
        selected = w._checkpoint(c, self.supervisor)
        (self.root / "POLICY_SELECTED.json").write_text(json.dumps(selected))
        w._split_guard(c, bank_document("test_compact15"), self.supervisor)
        with self.assertRaises(ValueError):
            w._split_guard(c | dict(checkpoint="other"), bank_document("test_compact15"), self.supervisor)
        with self.assertRaises(ValueError):
            w._split_guard(config("train"), bank_document(), self.supervisor)

    def test_family_binding_same_across_registered_layouts_but_constructor_hash_strict(self):
        def env(region):
            bank = bank_document(region)
            return SimpleNamespace(bank=bank, observation_size=635, active_actions=3, task_goal="unload",
                contracts=dict(controller=dict(id="weight_shift", target_foot="alternating"),
                    observation_version="obs635", observation_layout=dict(a=[0, 635]), abi="stage2"),
                identity=dict(model_xml_sha256=bank["model_xml_sha256"], gpu_option_overrides={}),
                reward_spec=dict(id="weight_shift", learning_reward_scale=.02),
                _rest_observation_spec=dict(pelvis_goal_z=.8))
        a, b = env("anchor15"), env("wide_stagger15")
        binding = w.binding(a, self.supervisor)
        self.assertEqual(binding, w.binding(b, self.supervisor))
        self.assertEqual(len(binding["environment"]["registered_train_geometry_ids"]), 2)
        self.assertEqual(len(binding["environment"]["all_source_geometry_ids"]), 4)
        self.assertNotIn("pose_bank_sha256", binding["environment"])
        partial = deepcopy(a)
        partial.task_goal, partial.active_actions = "redistribution", 2
        partial.reward_spec = dict(id="weight_shift", task_goal="redistribution", learning_reward_scale=.02)
        partial_binding = w.binding(partial, self.supervisor)
        self.assertEqual(partial_binding["action"]["active_actions"], 2)
        self.assertEqual(partial_binding["environment"]["task_goal"], "redistribution")
        self.assertNotEqual(partial_binding, binding)
        partial.active_actions = 3
        with self.assertRaises(ValueError):
            w.binding(partial, self.supervisor)
        b.identity["model_xml_sha256"] = "different"
        with self.assertRaises(ValueError):
            w.binding(b, self.supervisor)

    def test_evaluation_charges_actual_inner_calls_and_holds_policy_for_ten(self):
        env = FakeEnv()
        initial = env.initial()
        budget = Budget(32 * 500 * 6)
        calls = []
        def policy(state):
            calls.append(int(state.ticks[0]))
            return np.zeros((env.nworld, 26))
        rest = SimpleNamespace(headroom=lambda *a: True)
        backend = SimpleNamespace(jax=FakeJax, jp=np)
        with patch.dict(sys.modules, {"scripts.rest_worker": rest}):
            rows, trace, status = w.evaluate(env, initial, policy, budget, self.output, "zero", backend=backend)
        self.assertEqual(env.calls, 500)
        self.assertEqual(budget.actual["policy_decisions"], 500 * 6)
        self.assertEqual(calls, list(range(0, 5000, 100)))
        self.assertEqual(trace["qpos"].shape, (501, 6, 32))
        self.assertEqual(trace["policy_actions"].shape, (501, 6, 26))
        self.assertTrue(status["complete"])
        self.assertTrue(status["horizon_executed"])
        self.assertFalse(rows[0]["physical_valid"])

    def test_physical_terminal_does_not_charge_padded_scan_slots(self):
        env = FakeEnv(fail_after=3)
        budget = Budget(500 * 6)
        with patch.dict(sys.modules, {"scripts.rest_worker": SimpleNamespace(headroom=lambda *a: True)}):
            _, trace, status = w.evaluate(env, env.initial(), lambda s: np.zeros((6, 26)), budget,
                self.output, "failed", backend=SimpleNamespace(jax=FakeJax, jp=np))
        self.assertEqual(env.calls, 3)
        self.assertEqual(budget.actual["policy_decisions"], 18)
        self.assertEqual(len(trace["qpos"]), 4)
        self.assertEqual(status["status"], "PHYSICAL_TERMINAL")
        self.assertTrue(status["complete"])

    def test_explicit_task_classifier_bypasses_only_legacy_task_labels(self):
        env = FakeEnv(fail_after=1)
        summarize = env.summarize
        def columns(state):
            result = summarize(state)
            result.update(task_goal=["rest"]*6, physical_valid=[False]*6, task_success=[False]*6,
                phases=[dict(contact_transition=dict(duration_s=.02))]*6)
            return result
        env.summarize = columns
        from scripts.movement_preparation_worker import row_classifier
        with patch.dict(sys.modules, {"scripts.rest_worker": SimpleNamespace(headroom=lambda *a: True)}), \
                patch.object(w, "task_success", side_effect=AssertionError("No legacy classifier")), \
                patch.object(w, "unload_success", side_effect=AssertionError("No legacy release label")):
            rows, _, status = w.evaluate(env, env.initial(), lambda s: np.zeros((6, 26)), Budget(),
                self.output, "movement", backend=SimpleNamespace(jax=FakeJax, jp=np), row_classifier=row_classifier)
        self.assertEqual(env.calls, 1)
        self.assertEqual(status["status"], "PHYSICAL_TERMINAL")
        for row in rows:
            self.assertEqual(row["failure"], 3)
            self.assertFalse(row["physical_valid"])
            self.assertFalse(row["task_success"])
            self.assertFalse(row["unload_success"])
            self.assertEqual(row["phases"], dict(contact_transition=dict(duration_s=.02)))

    def test_generic_evaluator_does_not_gate_free_policy_support_or_clearance_rates(self):
        env = FakeEnv(fail_after=1)
        initial = env.initial()._replace(rate=np.full((6, 25), .2))
        with patch.dict(sys.modules, {"scripts.rest_worker": SimpleNamespace(headroom=lambda *a: True)}):
            _, trace, _ = w.evaluate(env, initial, lambda s: np.ones((6, 26)), Budget(),
                self.output, "free-policy", backend=SimpleNamespace(jax=FakeJax, jp=np))
        np.testing.assert_array_equal(trace["policy_actions"][1, :, 1:3], np.ones((6, 2)))

    def test_stage1_columns_preserve_own_physical_summary_without_stage2_claim(self):
        env = FakeEnv()
        columns = dict(start_id=["a", "a", "b", "b", "h", "h"],
            physical_valid=[True] * 6, goal_region=[True] * 6,
            family=["resting"] * 6, contacts=[{"LEFT_FOOT": "left_foot"}] * 6,
            efficient_upper_time_mean=[None] * 6)
        env.summarize = lambda state: columns
        with patch.dict(sys.modules, {"scripts.rest_worker": SimpleNamespace(headroom=lambda *a: True)}):
            rows, _, status = w.evaluate(env, env.initial(), lambda s: np.zeros((6, 26)), Budget(),
                self.output, "stage1", backend=SimpleNamespace(jax=FakeJax, jp=np))
        self.assertTrue(status["horizon_executed"])
        for row in rows:
            self.assertTrue(row["physical_valid"])
            self.assertTrue(row["goal_region"])
            self.assertFalse(row["stage2_qualification_applicable"])
            self.assertFalse(row["unload_success"])
            self.assertFalse(row["meaningful_partial"])
            self.assertIsNone(row["efficient_upper_time_mean"])

    def test_cooperative_stop_is_protocol_complete_not_physical_success(self):
        env = FakeEnv()
        budget = Budget()
        reserves = []
        def headroom(budget, reserve):
            reserves.append(reserve)
            return False
        with patch.dict(sys.modules, {"scripts.rest_worker": SimpleNamespace(headroom=headroom)}):
            rows, trace, status = w.evaluate(env, env.initial(), lambda s: None, budget,
                self.output, "stop", backend=SimpleNamespace(jax=FakeJax, jp=np))
        self.assertTrue(status["complete"])
        self.assertTrue(status["cooperative_headroom_stop"])
        self.assertFalse(any(r["physical_valid"] for r in rows))
        self.assertEqual(env.calls, 0)
        self.assertEqual(len(trace["qpos"]), 1)
        self.assertGreaterEqual(reserves[0], 180.)

    def test_quota_preflight_prevents_unreserved_backend_calls(self):
        env = FakeEnv()
        with patch.dict(sys.modules, {"scripts.rest_worker": SimpleNamespace(headroom=lambda *a: True)}):
            with self.assertRaises(ValueError):
                w.evaluate(env, env.initial(), lambda s: None, Budget(1), self.output, "quota",
                    backend=SimpleNamespace(jax=FakeJax, jp=np))
        self.assertEqual(env.calls, 0)

    def test_streamed_npz_keeps_passes_readable_without_replacing_literal_arrays(self):
        first = np.arange(12).reshape(2, 2, 3)
        second = np.zeros((4, 2, 3))
        w._save_traces(self.output, {"r00_zero_qpos": first})
        w._save_traces(self.output, {"r01_zero_qpos": second}, append=True)
        with np.load(self.output / "traces.npz", allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["r00_zero_qpos"], first)
            np.testing.assert_array_equal(archive["r01_zero_qpos"], second)
        with self.assertRaises(ValueError):
            w._save_traces(self.output, {"r00_zero_qpos": second}, append=True)

    def test_validate_partial_retains_all_trials_and_never_opens_training(self):
        bank = bank_document()
        self.supervisor.producer("bank", "author", {"bank.json": bank})
        b = SimpleNamespace(Env=FakeEnv, fixture=lambda *a: None, jp=np)
        env = FakeEnv(bank=bank, task_goal="redistribution")
        def evaluation(env, initial, policy, budget, output, label, **kwargs):
            rows = []
            for i in range(6):
                row = physical_row(env.starts[i // 2]["id"], w.FEET[i % 2], failure=14, success=False,
                    task_goal=env.task_goal,
                    target_force_reduction_fraction=0. if label == "zero" else .6)
                rows.append(row)
            return rows, {"qpos": np.zeros((2, 6, 32))}, dict(complete=True,
                cooperative_headroom_stop=False, policy_decisions=3000)
        with patch.object(w, "_device", return_value=b), patch.object(w, "_env", return_value=env), \
                patch.object(w, "_initial", return_value=env.initial()), patch.object(w, "evaluate", side_effect=evaluation):
            result = w.validate(config(), Budget(), self.output, self.supervisor)
        self.assertFalse(result["training_gate"])
        self.assertEqual(result["task_goal"], "redistribution")
        self.assertFalse(result["redistribution_gate"])
        self.assertFalse(result["unload_gate"])
        self.assertEqual(result["status"], "PARTIAL_ONLY")
        self.assertEqual(result["passes"], 2)
        accepted = json.loads((self.output / "validated-bank.json").read_text())
        self.assertEqual(len(accepted["starts"]), 3)
        self.assertFalse(accepted["stage2_qualification"]["resting_goal_qualified"])
        self.assertTrue((self.output / "traces.npz").is_file())
        for document in (result, accepted["stage2_qualification"],
                json.loads((self.output / "qualification.json").read_text()),
                json.loads((self.output / "evaluation.json").read_text())):
            self.assertEqual(document["positive_control_policy"], w.POSITIVE_CONTROL_POLICY)
            self.assertEqual(document["controller"]["revision"], 3)
            self.assertIsNot(document["positive_control_policy"], w.POSITIVE_CONTROL_POLICY)
        evaluation = json.loads((self.output / "evaluation.json").read_text())
        self.assertEqual(evaluation["arms"]["zero"]["comparator"], "zero_rates")
        self.assertEqual(evaluation["arms"]["positive-01"]["comparator"], w.POSITIVE_CONTROL_POLICY["id"])
        for qualification in result["qualifications"].values():
            for control in qualification["partial_controls"].values():
                self.assertEqual(control["policy_id"], w.POSITIVE_CONTROL_POLICY["id"])

    def qualify_redistribution(self, bank, *, bad_source=None, positive_ids=None):
        self.supervisor.producer("bank", "author", {"bank.json": bank})
        env = FakeEnv(nworld=2 * len(bank["starts"]), bank=bank, task_goal="redistribution")
        def evaluation(env, initial, policy, budget, output, label, **kwargs):
            rows = []
            for world in range(env.nworld):
                start_id = env.starts[int(initial.stance.start_index[world])]["id"]
                foot = w.FEET[world % 2]
                row = redistribution_row(start_id, foot)
                if label == "zero":
                    row.update(failure=14, success=False, redistribution_window_s=0.,
                        target_force_applied_N=80., target_force_endpoint_N=80., target_force_reduction_fraction=0.)
                if ((label == "zero" and start_id == bad_source) or (label != "zero" and (
                        (start_id == "b" and foot == "RIGHT_FOOT") or (positive_ids is not None and start_id not in positive_ids)))):
                    row.update(failure=13, success=False, actual_duration_s=5.27, duration_s=5.27,
                        stable_s=5.27, valid_contact_s=5.27, redistribution_window_s=0.)
                rows.append(row)
            return rows, {"qpos": np.zeros((2, env.nworld, 32))}, dict(complete=True,
                cooperative_headroom_stop=False, policy_decisions=500 * env.nworld)
        with patch.object(w, "_device", return_value=SimpleNamespace(jp=np)), \
                patch.object(w, "_env", return_value=env), patch.object(w, "_initial", return_value=env.initial()), \
                patch.object(w, "evaluate", side_effect=evaluation):
            report = w.validate(config(nworld=env.nworld), Budget(), self.output, self.supervisor)
        return report, json.loads((self.output / "validated-bank.json").read_text())

    def test_fresh_partial_qualification_opens_learning_with_one_train_maneuver_and_keeps_failure(self):
        report, accepted = self.qualify_redistribution(bank_document())
        self.assertTrue(report["training_gate"])
        self.assertTrue(report["redistribution_gate"])
        self.assertFalse(report["unload_gate"])
        self.assertEqual(report["feasible_train_start_ids"], ["a"])
        self.assertEqual(report["failed_positive_trials"], 1)
        self.assertEqual(len(accepted["starts"]), 3)
        self.assertNotIn("RIGHT_FOOT", report["qualifications"]["b"]["partial_controls"])
        failed = [r for r in report["qualifications"]["b"]["positive_trials"] if r["failure"] == 13]
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0]["target_foot"], "RIGHT_FOOT")
        w.training_admission(accepted, report)

    def test_failed_source_is_excluded_explicitly_without_relabeling_heldout(self):
        bank = bank_document()
        bank["starts"].append(deepcopy(bank["starts"][1]) | dict(id="c"))
        report, accepted = self.qualify_redistribution(bank, bad_source="b")
        self.assertTrue(report["training_gate"])
        self.assertEqual(report["source_rejected_start_ids"], ["b"])
        self.assertEqual({s["id"] for s in accepted["starts"]}, {"a", "h", "c"})
        self.assertEqual(next(s for s in accepted["starts"] if s["id"] == "h")["split"], "heldout")
        self.assertNotIn("h", report["feasible_train_start_ids"])
        w.training_admission(accepted, report)

    def test_only_heldout_positive_maneuvers_never_open_learning(self):
        report, _ = self.qualify_redistribution(bank_document(), positive_ids={"h"})
        self.assertFalse(report["training_gate"])
        self.assertEqual(report["feasible_train_start_ids"], [])
        self.assertTrue(report["qualifications"]["h"]["redistribution_both_feet"])

    def test_train_fake_scratch_counts_period_and_cooperative_final_checkpoint(self):
        bank = qualified_bank(task_goal="redistribution")
        self.supervisor.producer("bank", "validate", {"validated-bank.json": bank,
            "qualification.json": bank["stage2_qualification"]})
        env = FakeEnv(bank=bank)
        env.reset = env.initial
        learner = SimpleNamespace(environment_transitions=0, step=0, accepted=0, rejected=0,
            rollouts=0, bc_attempts=0, simulated_seconds=0.)
        configs, snapshots, reserves = [], [], []
        def ppo_config(**kwargs):
            configs.append(kwargs)
            return SimpleNamespace(**kwargs)
        def init(size, **kwargs):
            self.assertEqual(size, 635)
            return learner
        def training(rollout_env, state, *, budget, horizon, **kwargs):
            learner.environment_transitions += 6 * horizon
            learner.simulated_seconds += 6 * horizon * .2
            learner.rollouts += 1
            learner.step += 4
            learner.accepted += 4
            for _ in range(4):
                budget.charge("optimizer_updates")
            return state, learner, dict(proposals_finite=True, bc=None, mode="scratch")
        def save(path, learner, **kwargs):
            snapshots.append(dict(path=str(path), curriculum=deepcopy(kwargs["curriculum"])))
            path.mkdir()
        def headroom(budget, reserve):
            reserves.append(reserve)
            return len(reserves) < 3
        g = SimpleNamespace(PPOConfig=ppo_config, init_learner=init, train=training,
            training_kernels=lambda *args: "fake kernels", save_checkpoint=save)
        backend = SimpleNamespace(jax=FakeJax, g=g)
        period = lambda env, count: SimpleNamespace(env=env, count=count, decision_dt=.2)
        with patch.object(w, "_device", return_value=backend), patch.object(w, "_env", return_value=env), \
                patch.object(w, "binding", return_value={"family": "fake"}), patch.dict(sys.modules,
                    {"scripts.rest_worker": SimpleNamespace(headroom=headroom, PolicyPeriod=period)}):
            budget = Budget()
            report = w.train(config("train", updates=4), budget, self.output, self.supervisor)
        self.assertTrue(report["complete"])
        self.assertTrue(report["cooperative_headroom_stop"])
        self.assertEqual(report["completed_updates"], 2)
        self.assertEqual(report["RL_transitions"], 24)
        self.assertEqual(report["PPO_optimizer_attempts"], 8)
        self.assertEqual(report["inner_environment_calls"], 40)
        self.assertEqual(budget.actual, dict(policy_decisions=24, optimizer_updates=8))
        self.assertEqual(configs[0]["active_actions"], 2)
        self.assertEqual(report["task_goal"], "redistribution")
        self.assertFalse(report["unload_gate"])
        self.assertEqual(configs[0]["initial_std"], .4)
        self.assertEqual(configs[0]["learning_rate"], .0002)
        self.assertEqual(snapshots[-1]["curriculum"]["trained_geometry_ids"], [bank["layout"]["geometry_id"]])
        self.assertEqual(len(snapshots[-1]["curriculum"]["qualified_layouts"]), 1)
        self.assertTrue(all(r >= 240. for r in reserves))

    def test_resume_extends_actual_geometry_union_with_exact_family_contract(self):
        bank = qualified_bank()
        self.supervisor.producer("bank", "validate", {"validated-bank.json": bank,
            "qualification.json": bank["stage2_qualification"]})
        wide = bank_document("wide_stagger15")
        curriculum = dict(stage="weight_shift", task_goal="unload", trained_geometry_ids=[wide["layout"]["geometry_id"]],
            qualified_layouts=[wide["layout"]], jobs=["previous"], completed_rollouts=7)
        self.supervisor.producer("policy", "train", {"checkpoint/manifest.json": dict(curriculum=curriculum),
            "checkpoint/state.npz": b"fake state"})
        env = FakeEnv(bank=bank)
        env.reset = env.initial
        learner = SimpleNamespace(environment_transitions=84, step=28, accepted=26, rejected=2,
            rollouts=7, bc_attempts=0, simulated_seconds=16.8)
        def ppo_config(**kwargs):
            return SimpleNamespace(**kwargs)
        loads = []
        def load(path, *, expected_contracts):
            loads.append(expected_contracts)
            return learner, ppo_config(mode="scratch", learning_rate=.0002, initial_std=.4, epochs=2,
                minibatches=2, gamma=.999, gae_lambda=.995, active_actions=3, entropy_coefficient=.001), dict(curriculum=curriculum)
        def train(env, state, **kwargs):
            learner.rollouts += 1
            learner.environment_transitions += 12
            learner.step += 4
            learner.accepted += 4
            return state, learner, dict(proposals_finite=True)
        g = SimpleNamespace(PPOConfig=ppo_config, load_checkpoint=load, train=train,
            training_kernels=lambda *args: None, save_checkpoint=lambda *args, **kwargs: None)
        with patch.object(w, "_device", return_value=SimpleNamespace(jax=FakeJax, g=g)), \
                patch.object(w, "_env", return_value=env), patch.object(w, "binding", return_value={"exact": "family"}), \
                patch.dict(sys.modules, {"scripts.rest_worker": SimpleNamespace(headroom=lambda *args: True,
                    PolicyPeriod=lambda env, count: env)}):
            report = w.train(config("train", updates=1, checkpoint_job="policy", checkpoint="checkpoint"),
                Budget(), self.output, self.supervisor)
        self.assertEqual(loads, [{"exact": "family"}])
        self.assertEqual(report["RL_transitions"], 12)
        self.assertEqual(report["PPO_optimizer_attempts"], 4)
        self.assertEqual(set(report["curriculum"]["trained_geometry_ids"]),
            {bank["layout"]["geometry_id"], wide["layout"]["geometry_id"]})
        self.assertEqual(report["curriculum"]["jobs"], ["previous", "current"])
        self.assertEqual(curriculum["trained_geometry_ids"], [wide["layout"]["geometry_id"]])

    def test_partial_resume_rejects_old_task_curriculum_before_any_rollout(self):
        bank = qualified_bank(task_goal="redistribution")
        self.supervisor.producer("bank", "validate", {"validated-bank.json": bank,
            "qualification.json": bank["stage2_qualification"]})
        self.supervisor.producer("policy", "train", {"checkpoint/manifest.json": {}, "checkpoint/state.npz": b"old state"})
        configs = []
        def cfg(**kwargs):
            configs.append(SimpleNamespace(**kwargs))
            return configs[-1]
        def load(path, *, expected_contracts):
            self.assertEqual(expected_contracts, dict(task_goal="redistribution"))
            return SimpleNamespace(bc_attempts=0), configs[-1], dict(curriculum=dict(task_goal="unload"))
        backend = SimpleNamespace(jax=FakeJax, g=SimpleNamespace(PPOConfig=cfg, load_checkpoint=load))
        with patch.object(w, "_device", return_value=backend), \
                patch.object(w, "_env", return_value=FakeEnv(bank=bank)), \
                patch.object(w, "binding", return_value=dict(task_goal="redistribution")), \
                patch.dict(sys.modules, {"scripts.rest_worker": SimpleNamespace(headroom=lambda *args: True,
                    PolicyPeriod=lambda env, count: env)}), self.assertRaises(ValueError):
            w.train(config("train", updates=1, checkpoint_job="policy", checkpoint="checkpoint"),
                Budget(), self.output, self.supervisor)
        self.assertEqual(configs[-1].active_actions, 2)
        self.assertFalse((self.output / "metrics.jsonl").exists())

    def test_expansion_requires_ten_actual_validation_episodes_each_foot(self):
        anchor = qualified_bank()
        manifest = dict(curriculum=dict(qualified_layouts=[anchor["layout"]]))
        self.supervisor.producer("policy", "train", {"checkpoint/manifest.json": manifest, "checkpoint/state.npz": b"state"})
        c = config("train", phase="layout_family", layout_id="wide_stagger15",
            checkpoint_job="policy", checkpoint="checkpoint", trace_job="competence")
        frozen = w._checkpoint(c, self.supervisor)
        geometry = bank_document("validation_offset15")["layout"]["geometry_id"]
        rows = [physical_row(foot=foot, repeat=i, world=world, geometry_id=geometry,
            frozen_policy_sha256=frozen["state_sha256"]) for i in range(10) for world, foot in enumerate(w.FEET)]
        report = dict(evaluation_scope="validation", partition="validation", task_goal="unload", optimizer_updates=0, frozen_checkpoint=frozen,
            geometry_id=geometry, cooperative_headroom_stop=False, stats_adaptation=False, arms=dict(ppo=rows))
        job = self.supervisor.producer("competence", "evaluate", {"evaluation.json": report}, phase="validation")
        wide = qualified_bank("wide_stagger15")
        api = w._curriculum()
        original = api.training_layouts
        def layouts(candidates, ids, *, task, **kwargs):
            self.assertEqual(task, "unload")
            return original(candidates, ids, **kwargs)
        with patch.object(api, "training_layouts", side_effect=layouts):
            w._expansion(c, wide, self.supervisor)
        report["arms"]["ppo"].pop()
        path = Path(job["output"]) / "evaluation.json"
        path.write_text(json.dumps(report))
        job["details"]["files"]["evaluation.json"] = w._sha(path)
        with patch.object(api, "training_layouts", side_effect=layouts), self.assertRaises(ValueError):
            w._expansion(c, wide, self.supervisor)

    def test_partial_expansion_uses_seen_competence_and_never_calls_it_unload(self):
        anchor = qualified_bank(task_goal="redistribution")
        wide = qualified_bank("wide_stagger15", task_goal="redistribution")
        manifest = dict(curriculum=dict(task_goal="redistribution", qualified_layouts=[anchor["layout"]]))
        self.supervisor.producer("policy", "train", {"checkpoint/manifest.json": manifest, "checkpoint/state.npz": b"state"})
        c = config("train", phase="layout_family", layout_id="wide_stagger15", checkpoint_job="policy",
            checkpoint="checkpoint", trace_job="competence")
        frozen = w._checkpoint(c, self.supervisor)
        rows = [redistribution_row(foot=foot, repeat=i, world=j, failure=13 if i < 2 else 0,
            geometry_id=anchor["layout"]["geometry_id"], frozen_policy_sha256=frozen["state_sha256"])
            for i in range(10) for j, foot in enumerate(w.FEET)]
        report = dict(task_goal="redistribution", evaluation_scope="validation", partition="train",
            frozen_checkpoint=frozen, geometry_id=anchor["layout"]["geometry_id"], optimizer_updates=0,
            cooperative_headroom_stop=False, stats_adaptation=False, arms=dict(ppo=rows))
        self.supervisor.producer("competence", "evaluate", {"evaluation.json": report}, phase="validation")
        calls = []
        def layouts(candidates, ids, *, task, competence, stage):
            calls.append(dict(task=task, competence=competence))
            self.assertEqual(task, "redistribution")
            self.assertEqual(stage, "layout_family")
            self.assertEqual(len({x["geometry_id"] for x in candidates if x["partition"] == "train"}), 2)
            for foot in w.FEET:
                self.assertEqual(competence[foot], dict(episodes=10, valid_redistribution_rate=.8))
            return candidates
        with patch.object(w, "_curriculum", return_value=SimpleNamespace(training_layouts=layouts)):
            w._expansion(c, wide, self.supervisor)
        self.assertEqual(len(calls), 1)

    def evaluation_fixture(self, region="validation_offset15", task_goal="unload"):
        bank = qualified_bank(region, task_goal=task_goal)
        self.supervisor.producer("bank", "validate", {"validated-bank.json": bank})
        self.supervisor.producer("policy", "train", {"checkpoint/manifest.json": {}, "checkpoint/state.npz": b"state"})
        c = config("evaluate", phase="validation", layout_id=region,
            checkpoint_job="policy", checkpoint="checkpoint")
        learner = SimpleNamespace(bc_attempts=0, stats=np.arange(3.))
        cfg = SimpleNamespace(mode="scratch", active_actions=2 if task_goal == "redistribution" else 3)
        manifest = dict(curriculum=dict(task_goal=task_goal, trained_geometry_ids=[bank_document()["layout"]["geometry_id"]]))
        loads = []
        def load(path, *, expected_contracts):
            loads.append(expected_contracts)
            return learner, cfg, manifest
        backend = SimpleNamespace(jax=FakeJax, jp=np, g=SimpleNamespace(load_checkpoint=load))
        return bank, c, backend, learner, loads

    def fake_comparator(self, env, initial, policy, budget, output, label, **kwargs):
        rows = [(redistribution_row if env.task_goal == "redistribution" else physical_row)(
            env.starts[int(initial.stance.start_index[i])]["id"], w.FEET[i % 2],
            failure=14 if label.endswith("zero") else 0) for i in range(6)]
        if label.endswith("stage1"):
            for row in rows:
                row.pop("readiness_contract")
                row.pop("unload_window")
                row.update(physical_valid=True)
        trace = {k: np.zeros((2, 6, width)) for k, width in
            (("qpos", 32), ("qvel", 31), ("ctrl", 25), ("eq_active", 2), ("policy_actions", 26))}
        trace.update(done=np.zeros((2, 6), bool), failure=np.zeros((2, 6), int))
        budget.charge("policy_decisions", 3000)
        return rows, trace, dict(complete=True, cooperative_headroom_stop=False, policy_decisions=3000)

    def test_gpu_evaluation_fake_keeps_missing_stage1_honest_and_stats_frozen(self):
        bank, c, backend, learner, loads = self.evaluation_fixture()
        env = FakeEnv(bank=bank)
        with patch.object(w, "_device", return_value=backend), patch.object(w, "_env", return_value=env), \
                patch.object(w, "binding", return_value={"family": "exact expected"}), \
                patch.object(w, "_initial", side_effect=lambda *args, **kwargs: env.initial()), \
                patch.object(w, "_stage1_baseline", side_effect=ValueError("historical version mismatch")), \
                patch.object(w, "evaluate", side_effect=self.fake_comparator), \
                patch.dict(sys.modules, {"scripts.rest_worker": SimpleNamespace(headroom=lambda *args: True)}):
            report = w.gpu_evaluation(c, Budget(24000), self.output, self.supervisor)
        self.assertEqual(loads, [{"family": "exact expected"}])
        self.assertFalse(report["stats_adaptation"])
        np.testing.assert_array_equal(learner.stats, np.arange(3.))
        self.assertFalse(report["stage1_baseline"]["available"])
        self.assertFalse(report["stage1_baseline"]["fabricated_zero"])
        self.assertEqual(report["arms"]["stage1"], [])
        self.assertEqual(report["policy_decisions"], 18000)
        self.assertEqual(len(report["arms"]["ppo"]), 12)
        self.assertTrue((self.output / "traces.npz").is_file())
        self.assertEqual(report["positive_control_policy"], w.POSITIVE_CONTROL_POLICY)
        self.assertEqual(report["positive_control_policy"]["revision"], 3)
        self.assertEqual(report["controller"]["revision"], 3)
        stored = json.loads((self.output / "evaluation.json").read_text())
        self.assertEqual(stored["positive_control_policy"], report["positive_control_policy"])

    def test_seen_partial_evaluation_uses_failed_attempt_goal_without_inheriting_positive_proof(self):
        bank, c, backend, _, _ = self.evaluation_fixture("anchor15", task_goal="redistribution")
        bank["stage2_qualification"]["qualifications"]["b"]["partial_controls"].pop("RIGHT_FOOT")
        producer = self.supervisor.get("bank")
        path = Path(producer["output"]) / "validated-bank.json"
        path.write_text(json.dumps(bank))
        producer["details"]["files"]["validated-bank.json"] = w._sha(path)
        def evaluate(env, initial, policy, budget, output, label, **kwargs):
            rows, trace, status = self.fake_comparator(env, initial, policy, budget, output, label, **kwargs)
            if label.endswith("positive"):
                for row in rows:
                    if row["start_id"] == "b" and row["target_foot"] == "RIGHT_FOOT":
                        row.update(failure=13, success=False)
            return rows, trace, status
        with patch.object(w, "_device", return_value=backend), \
                patch.object(w, "_env", new=lambda *args: FakeEnv(bank=bank)), \
                patch.object(w, "binding", new=lambda *args: {}), \
                patch.object(w, "_initial", new=lambda b, env, *args, **kwargs: env.initial()), \
                patch.object(w, "evaluate", new=evaluate), \
                patch.object(w, "_stage1_baseline", side_effect=ValueError("Unavailable historical version")), \
                patch.dict(sys.modules, {"scripts.rest_worker": SimpleNamespace(headroom=lambda *args: True)}):
            report = w.gpu_evaluation(c, Budget(24000), self.output, self.supervisor)
        self.assertEqual(report["geometry_exposure"], "seen")
        self.assertEqual(report["task_goal"], "redistribution")
        self.assertEqual(report["active_actions"], 2)
        self.assertFalse(report["unload_gate"])
        self.assertTrue(report["generalization_unmet"])
        failed = [r for r in report["arms"]["positive"] if r["failure"] == 13]
        self.assertEqual(len(failed), 2)
        self.assertTrue(all(not r["positive_goal_qualified_for_start"] for r in failed))
        self.assertTrue(all(r["goal_command"][2] == 0. for r in failed))
        self.assertTrue(all(r["redistribution_success"] and not r["unload_success"] for r in report["arms"]["ppo"]))
        self.assertTrue(all(r["goal_command"] is None for r in report["arms"]["ppo"]))

    def test_evaluation_releases_stage2_before_stage1_and_uses_common_initialization(self):
        bank, c, backend, _, _ = self.evaluation_fixture("anchor15", task_goal="redistribution")
        owners, events = [], []
        def make_env(*args, **kwargs):
            env = FakeEnv(bank=bank)
            owners.append(weakref.ref(env))
            return env
        def baseline(*args):
            self.assertIsNone(owners[0]())
            self.assertEqual(len(events), 6)
            env = FakeBaselineEnv(bank=bank)
            owners.append(weakref.ref(env))
            return env, lambda state: np.zeros((6, 26)), dict(available=True, state_sha256="baseline")
        def evaluation(env, initial, policy, budget, output, label, **kwargs):
            events.append(label)
            if label.endswith("stage1"):
                self.assertIsNone(owners[0]())
            return self.fake_comparator(env, initial, policy, budget, output, label, **kwargs)
        # Plain replacement functions must not retain env arguments in Mock.call_args.
        with patch.object(w, "_device", return_value=backend), patch.object(w, "_env", new=make_env), \
                patch.object(w, "binding", new=lambda *args: {"family": "exact expected"}), \
                patch.object(w, "_initial", new=lambda b, env, *args, **kwargs: env.initial()), \
                patch.object(w, "_stage1_baseline", new=baseline), patch.object(w, "evaluate", new=evaluation), \
                patch.object(FakeJax, "clear_caches") as clear, \
                patch.dict(sys.modules, {"scripts.rest_worker": SimpleNamespace(headroom=lambda *args: True)}):
            report = w.gpu_evaluation(c, Budget(24000), self.output, self.supervisor)
        self.assertTrue(all(ref() is None for ref in owners))
        self.assertEqual(clear.call_count, 2)
        self.assertEqual(events[-2:], ["r00_stage1", "r01_stage1"])
        self.assertEqual(report["policy_decisions"], 24000)
        self.assertTrue(report["stage1_baseline"]["available"])
        self.assertEqual(report["geometry_exposure"], "seen")
        self.assertEqual(report["stage1_baseline"]["initial_state_scope"], w.MATCHED_INITIAL_SCOPE)
        self.assertFalse(report["stage1_baseline"]["independent_preparation_used_for_task_start"])
        self.assertEqual(len(report["arms"]["stage1"]), 12)
        for row in report["arms"]["stage1"]:
            self.assertEqual(row["policy_sha256"], "baseline")
            self.assertTrue(row["physical_valid"])
            self.assertFalse(row["unload_success"])
            self.assertIsNone(row["goal_command"])
        with np.load(self.output / "traces.npz", allow_pickle=False) as archive:
            self.assertEqual(archive["r00_stage1_qpos"].shape, (2, 6, 32))
            np.testing.assert_array_equal(archive["r00_stage1_start_ids"], archive["r00_ppo_start_ids"])
            np.testing.assert_array_equal(archive["r00_common_initial_stamina"], np.tile([.93, .87], (6, 1)))
        provenance = json.loads((self.output / "matched-initialization.json").read_text())
        self.assertEqual(len(provenance["stage1_admissions"]), 2)
        for common, proof in zip(provenance["common_states"], provenance["stage1_admissions"]):
            self.assertEqual(common["common_initial_state_sha256"], proof["common_initial_state_sha256"])
            self.assertTrue(all(proof["admitted"]))

    def test_serial_stage1_initialization_failure_is_reported_not_a_fake_zero_baseline(self):
        bank, c, backend, _, _ = self.evaluation_fixture()
        def baseline(*args):
            return FakeBaselineEnv(bank=bank), lambda state: None, dict(available=True, state_sha256="baseline", fabricated_zero=False)
        with patch.object(w, "_device", return_value=backend), \
                patch.object(w, "_env", new=lambda *args: FakeEnv(bank=bank)), \
                patch.object(w, "binding", new=lambda *args: {}), \
                patch.object(w, "_initial", new=lambda b, env, *args, **kwargs: env.initial()), \
                patch.object(w, "_stage1_baseline", new=baseline), \
                patch.object(w, "_matched_stage1_initial", side_effect=ValueError("Wrong common source order")), \
                patch.object(w, "evaluate", side_effect=self.fake_comparator) as evaluate, \
                patch.dict(sys.modules, {"scripts.rest_worker": SimpleNamespace(headroom=lambda *args: True)}):
            report = w.gpu_evaluation(c, Budget(24000), self.output, self.supervisor)
        self.assertFalse(report["stage1_baseline"]["available"])
        self.assertFalse(report["stage1_baseline"]["fabricated_zero"])
        self.assertEqual(report["stage1_baseline"]["status"], "INITIALIZATION_FAILED")
        self.assertEqual(report["arms"]["stage1"], [])
        self.assertEqual(evaluate.call_count, 6)

    def test_serial_baseline_is_not_constructed_after_cooperative_stop(self):
        bank, c, backend, _, _ = self.evaluation_fixture()
        with patch.object(w, "_device", return_value=backend), \
                patch.object(w, "_env", new=lambda *args: FakeEnv(bank=bank)), \
                patch.object(w, "binding", new=lambda *args: {}), \
                patch.object(w, "_initial", new=lambda b, env, *args, **kwargs: env.initial()), \
                patch.object(w, "evaluate", side_effect=self.fake_comparator), \
                patch.object(w, "_stage1_baseline", side_effect=AssertionError("No baseline construction")), \
                patch.dict(sys.modules, {"scripts.rest_worker": SimpleNamespace(headroom=lambda *args: False)}):
            report = w.gpu_evaluation(c, Budget(24000), self.output, self.supervisor)
        self.assertTrue(report["complete"])
        self.assertTrue(report["cooperative_headroom_stop"])
        self.assertEqual(report["stage1_baseline"]["status"], "COOPERATIVE_STOP")

    def test_stage1_baseline_loads_historical_contract_exactly_into_its_own_abi(self):
        bank = bank_document("validation_offset15")
        historical = w._read(w.BASELINE / "manifest.json")
        for name in ("manifest.json", "state.npz"):
            self.supervisor.rules["old_account_sha256"][str(w.BASELINE / name)] = w._sha(w.BASELINE / name)
        clones, loads = [], []
        def factory(nworld, clone, **kwargs):
            clones.append(clone)
            return SimpleNamespace(observation_size=459, active_actions=2,
                contracts=dict(observation_version="resting_posture2_observation_v1"),
                identity=dict(model_xml_sha256=bank["model_xml_sha256"]), controller_spec=clone["controller"])
        def loader(path, *, expected_contracts):
            loads.append(expected_contracts)
            return SimpleNamespace(bc_attempts=0), SimpleNamespace(mode="scratch", active_actions=2), historical
        def fake_import(name, *args, **kwargs):
            if name == "boulder_v1.gpu_stance_env":
                return SimpleNamespace(GpuStanceEnv=factory)
            return forbidden_engines(name, *args, **kwargs)
        backend = SimpleNamespace(g=SimpleNamespace(load_checkpoint=loader), fixture=lambda *args: None)
        with patch("builtins.__import__", side_effect=fake_import):
            env, _, report = w._stage1_baseline(backend, config(), bank, self.supervisor)
        self.assertEqual(loads, [historical["contracts"]])
        self.assertEqual(env.observation_size, 459)
        self.assertEqual(env.active_actions, 2)
        self.assertEqual(clones[0]["controller"]["posture_elbow_range_rad"], .45)
        self.assertEqual(clones[0]["controller"]["posture_reference_tau_s"], 3.)
        self.assertEqual(clones[0]["policy_decimation"], 10)
        self.assertNotIn("failure_base", clones[0]["reward"])
        self.assertFalse(report["stage2_action_authority"])
        self.assertIn("explicit_geometry_transfer", report["scope"])
        self.assertEqual(bank["controller"]["action_mode"], "motor_rates")

    def test_video_source_is_display_only_without_rollout_or_policy_calls(self):
        tree = ast.parse((ROOT / "scripts/stage2_worker.py").read_text())
        video = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "video")
        called = {node.func.attr for node in ast.walk(video)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)}
        self.assertTrue({"_copy_state", "_camera", "_encode", "render"} <= called)
        self.assertFalse({"mj_step", "mj_forward", "step", "infer", "reset", "physics", "train"} & called)
        helper_tree = ast.parse((ROOT / "scripts/stage1_video.py").read_text())
        copy_state = next(node for node in helper_tree.body if isinstance(node, ast.FunctionDef) and node.name == "_copy_state")
        helper_calls = {node.func.attr for node in ast.walk(copy_state)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)}
        self.assertEqual(helper_calls, {"mj_kinematics", "mj_camlight"})

    def test_native_dispatch_delegates_once_with_the_sealed_bank(self):
        bank = bank_document()
        self.supervisor.producer("bank", "author", {"bank.json": bank})
        from unittest.mock import Mock
        native = Mock(return_value=dict(complete=True, scope="constant_positive_control"))
        c = config("native", nworld=1, repeats=32)
        with patch.dict(sys.modules, {"scripts.stage2_native": SimpleNamespace(run=native)}):
            result = w.run(c, Budget(), self.output, self.supervisor)
        self.assertEqual(result["scope"], "constant_positive_control")
        self.assertEqual(native.call_count, 1)
        self.assertEqual(native.call_args.args[-1], bank)

    def selection_producers(self, task_goal="unload", **changes):
        trained = changes.get("trained_geometry_ids", [])
        manifest = dict(config=dict(active_actions=2 if task_goal == "redistribution" else 3),
            contracts=dict(environment=dict(task_goal=task_goal)), curriculum=dict(trained_geometry_ids=trained))
        self.supervisor.producer("policy", "train", {"checkpoint/manifest.json": manifest, "checkpoint/state.npz": b"state"})
        c = config("select", checkpoint_job="policy", checkpoint="checkpoint", trace_job="evaluation")
        frozen = w._checkpoint(c, self.supervisor)
        geometry = bank_document("validation_offset15")["layout"]["geometry_id"]
        learned, zero, positive = [], [], []
        for repeat in range(10):
            for world, foot in enumerate(w.FEET):
                goal = [.03 if foot == "LEFT_FOOT" else -.03, .4, 0.] if task_goal == "redistribution" else [.06, 0., .005]
                row = (redistribution_row if task_goal == "redistribution" else physical_row)(
                    foot=foot, repeat=repeat, world=world, geometry_id=changes.get("geometry_id", geometry),
                    frozen_policy_sha256=frozen["state_sha256"], goal_command=goal)
                learned.append(row)
                positive.append(deepcopy(row))
                zero.append(row | dict(failure=14, success=False, goal_command=[0., 1., 0.],
                    target_force_applied_N=80., target_force_endpoint_N=80.))
        report = dict(evaluation_scope="validation", partition="validation", cooperative_headroom_stop=False,
            task_goal=task_goal,
            frozen_checkpoint=frozen, policy_source="policy", checkpoint="checkpoint", optimizer_updates=0,
            stats_adaptation=False, geometry_id=geometry, trained_geometry_ids=[], arms=dict(ppo=learned, zero=zero, positive=positive)) | changes
        producer = self.supervisor.producer("evaluation", "evaluate", {"evaluation.json": report,
            "traces.npz": b"fake sealed trace", "model.xml": b"<mujoco/>"},
            phase="validation", checkpoint_job="policy", checkpoint="checkpoint")
        return c, report, producer

    def test_selection_is_validation_only_exact_checkpoint_and_write_once(self):
        c, report, producer = self.selection_producers()
        result = w.select(c, Budget(), self.output, self.supervisor)
        self.assertTrue(result["complete"])
        selected = json.loads((self.root / "POLICY_SELECTED.json").read_text())
        self.assertEqual(selected["state_sha256"], report["frozen_checkpoint"]["state_sha256"])
        self.assertEqual(selected["validation_sha256"], producer["details"]["files"]["evaluation.json"])
        with self.assertRaises(ValueError):
            w.select(c, Budget(), self.output, self.supervisor)

    def test_selection_rejects_test_evidence_even_when_successful(self):
        c, _, _ = self.selection_producers(evaluation_scope="test", partition="test")
        with self.assertRaises(ValueError):
            w.select(c, Budget(), self.output, self.supervisor)
        self.assertFalse((self.root / "POLICY_SELECTED.json").exists())

    def test_selection_rejects_missing_side_and_changed_policy_hash(self):
        c, report, producer = self.selection_producers()
        for mutate in (lambda r: r["arms"]["ppo"].pop(),
                lambda r: r["arms"]["ppo"][0].update(frozen_policy_sha256="changed"),
                lambda r: r["arms"]["positive"][0].update(task_goal="wrong"),
                lambda r: [row.update(failure=3) for row in r["arms"]["ppo"][:6]]):
            altered = deepcopy(report)
            mutate(altered)
            path = Path(producer["output"]) / "evaluation.json"
            path.write_text(json.dumps(altered))
            producer["details"]["files"]["evaluation.json"] = w._sha(path)
            with self.assertRaises(ValueError):
                w.select(c, Budget(), self.output, self.supervisor)

    def test_fixed_layout_partial_selection_accepts_eighty_percent_not_perfection(self):
        geometry = bank_document()["layout"]["geometry_id"]
        c, report, producer = self.selection_producers(task_goal="redistribution", partition="train",
            geometry_id=geometry, trained_geometry_ids=[geometry])
        for row in report["arms"]["ppo"][:4]:
            row.update(failure=13, success=False)
        for row in report["arms"]["positive"]:
            row.update(failure=13, success=False)
        path = Path(producer["output"]) / "evaluation.json"
        path.write_text(json.dumps(report))
        producer["details"]["files"]["evaluation.json"] = w._sha(path)
        result = w.select(c, Budget(), self.output, self.supervisor)["policy_selected"]
        self.assertEqual(result["task_goal"], "redistribution")
        self.assertTrue(result["fixed_layout_only"])
        self.assertTrue(result["generalization_unmet"])
        self.assertFalse(result["unload_gate"])
        self.assertFalse(result["full_unload_demonstrated"])
        for foot in w.FEET:
            self.assertEqual(result["competence"][foot], dict(episodes=10, valid_redistribution_rate=.8))
            self.assertEqual(result["positive_control_competence"][foot]["valid_redistribution_rate"], 0.)

    def test_partial_selection_rejects_below_rate_short_counts_or_legacy_goal_misses(self):
        c, report, producer = self.selection_producers(task_goal="redistribution")
        for case in ("rate", "count", "legacy"):
            altered = deepcopy(report)
            if case == "rate":
                for row in altered["arms"]["ppo"][:6]:
                    row.update(failure=13, success=False)
            elif case == "count":
                for rows in altered["arms"].values():
                    rows.pop()
            else:
                for row in altered["arms"]["ppo"]:
                    row.update(failure=14, success=False)
            path = Path(producer["output"]) / "evaluation.json"
            path.write_text(json.dumps(altered))
            producer["details"]["files"]["evaluation.json"] = w._sha(path)
            with self.assertRaises(ValueError):
                w.select(c, Budget(), self.output, self.supervisor)
        self.assertFalse((self.root / "POLICY_SELECTED.json").exists())

    def test_dispatch_binds_operations_and_rejects_unimplemented_knobs(self):
        for operation, mode in w.OPERATIONS.items():
            if operation == "native":
                continue
            name = "gpu_evaluation" if operation == "evaluate" else operation
            with patch.object(w, name, return_value=dict(complete=True)) as handler:
                self.assertTrue(w.run(config(operation), Budget(), self.output, self.supervisor)["complete"])
                handler.assert_called_once()
        for changes in (dict(mode="gpu_train"), dict(action_scale=.5), dict(reward_variant="baseline"), dict(variant=1)):
            with self.assertRaises(ValueError):
                w.run(config("author", **changes), Budget(), self.output, self.supervisor)

    def test_main_author_diagnostic_branch_and_grid_exception_are_preserved(self):
        bank = bank_document()
        self.supervisor.producer("bank", "author", {"bank.json": bank})
        from unittest.mock import Mock
        diagnose = Mock(return_value=dict(complete=True, diagnostic_only=True))
        c = config("author", candidate=255, trace_job="recording", lateral_m=.18, clearance_m=.02)
        budget = Budget()
        with patch.dict(sys.modules, {"scripts.stage2_diagnose": SimpleNamespace(run=diagnose)}), \
                patch.object(w, "control_grid", side_effect=AssertionError("Diagnostic must bypass control grid")):
            result = w.run(c, budget, self.output, self.supervisor)
        self.assertTrue(result["diagnostic_only"])
        diagnose.assert_called_once_with(c, budget, self.output, self.supervisor, bank)
        with self.assertRaises(ValueError):
            w.run(c | dict(trace_job=None), budget, self.output, self.supervisor)


if __name__ == "__main__":
    unittest.main()
