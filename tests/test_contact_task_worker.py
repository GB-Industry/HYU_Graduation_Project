"""Fake-source/NumPy owners plus fenced /tmp/opencode receipt-lifecycle tests.

No real campaign/account, engine, GPU, physics or subprocess. One CPU-only
learner smoke initializes numeric NN/optimizer state and rolls out fake steps.

Run: .venv/bin/python -B tests/test_contact_task_worker.py
"""
import builtins
from collections import namedtuple
from copy import deepcopy
import json
import io
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import SimpleNamespace as S, ModuleType
import unittest
from unittest.mock import Mock, patch
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import contact_task_worker as w
from scripts import run_contact_task_campaign as runner
from scripts import autonomous_contact_task_worker as autonomous
from scripts import run_autonomous_contact_task_campaign as autonomous_runner
from scripts.stage1_campaign import HardViolation

IMPORT = builtins.__import__
NATIVE_SOURCES = ("scripts/stage2_native.py", "scripts/contact_task_native.py",
    "scripts/autonomous_contact_task_worker.py", *("src/boulder_v1/"+name+".py" for name in
    ("grasp", "support", "runtime", "motor_skill", "reference_control", "support_allocation", "fatigue", "contact", "execution")))


def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name.split(".")[0] in ("mujoco", "jax", "warp", "torch", "boulder_v1", "optax", "OpenGL"):
        raise AssertionError("No backend/account import: "+name)
    return IMPORT(name, globals, locals, fromlist, level)


def leaves(value):
    if isinstance(value, dict):
        return [leaf for item in value.values() for leaf in leaves(item)]
    if isinstance(value, (tuple, list)):
        return [leaf for item in value for leaf in leaves(item)]
    return [value]


def backend():
    return S(jp=np, jax=S(jit=lambda f: f, block_until_ready=lambda x: x,
        clear_caches=lambda: None, tree=S(leaves=leaves),
        vmap=lambda f: lambda values: np.asarray([f(v) for v in values]),
        random=S(PRNGKey=lambda seed: np.array([seed, seed]), fold_in=lambda key, i: key+i)))


def numeric_checkpoint(path, contract, history=None, *, bc_attempts=0, weight=0.):
    path.mkdir()
    width = contract["observation"]["size"]
    arrays = dict(leaf_0000=np.zeros((width, 128), np.float32), leaf_0001=np.zeros(width, np.float32),
        leaf_0002=np.zeros(width, np.float32), leaf_0003=np.asarray(bc_attempts, np.int32),
        leaf_0004=np.asarray(0, np.int32), leaf_0005=np.asarray(0, np.int32))
    arrays["leaf_0000"][0, 0] = weight
    with (path/"state.npz").open("xb") as stream:
        np.savez(stream, **arrays)
    manifest = dict(schema="boulder_gpu_learner_v1", state_sha256=w._sha(path/"state.npz"),
        contracts=contract, config=w._ppo_profile(contract["action"]["active_actions"]), curriculum=dict(teacher_free=True) if history is None else history,
        arrays={name: dict(shape=list(value.shape), dtype=str(value.dtype)) for name, value in arrays.items()})
    w._write(path/"manifest.json", manifest)
    return manifest


def sealed_receipts(job):
    """Synthetic closeout receipts; source text is archived, never imported."""
    directory = Path(job["output"])
    sources = job.setdefault("sources", {"synthetic.py": w.hashlib.sha256(b"# inert synthetic source\n").hexdigest()})
    with zipfile.ZipFile(directory/"source.zip", "x") as archive:
        for name, expected in sources.items():
            data = (ROOT/name).read_bytes() if (ROOT/name).is_file() else b"# inert synthetic source\n"
            assert w.hashlib.sha256(data).hexdigest() == expected
            archive.writestr(name, data)
    w._write(directory/"sourcezip.json", dict(schema="long_stage2_sourcezip_v1", sources=sources, sha256=w._sha(directory/"source.zip")))
    w._write(directory/"result.json", dict(schema="stage1_result_v1", complete=True,
        actual_resources=dict.fromkeys(("episodes", "evaluation", "teacher", "policy_decisions", "native_intervals", "optimizer_updates"), 0)))
    job["fingerprint"] = w.hashlib.sha256(json.dumps(dict(config=job["config"], sources=sources), sort_keys=True).encode()).hexdigest()
    job["details"]["files"].update({name: w._sha(directory/name) for name in ("source.zip", "sourcezip.json", "result.json")})
    return job


Data = namedtuple("Data", "qpos qvel ctrl eq_active")
State = namedtuple("State", "data metrics done failure operational_abort ticks obs start_index")


class FakeEnv:
    """Deliberately not a physics model; synthetic outcomes test data plumbing."""
    early_world = False
    terminal_ticks = None
    terminal_failure = 0

    def __init__(self, nworld, bank, tasks, controller="task_space", **kwargs):
        self.nworld, self.bank, self.tasks, self.controller = nworld, bank, tasks, controller
        self.step_calls = 0
        self.starts = bank["starts"]
        self.task_ids = [w._pure().task.bind_task(t, bank["fixture_metadata"]["scene"])["task_id"] for t in tasks]
        self.prep_valid = np.ones(len(self.starts), bool)
        self.prep_report = [dict(id=s["id"], prep_valid=True) for s in self.starts]
        abi, self.action_size = w._pure().brake.action_contract(controller)
        self.active_actions = self.action_size
        self.observation_size, self.holds = 636, tuple(w._pure().layout.HOLD_ORDER)
        self.dt, self.decision_dt, self.horizon_s = .002, .02, 12.
        self.identity = dict(model_xml_sha256=bank["model_xml_sha256"])
        self.contracts = dict(abi=abi, observation_version=w.OBSERVATION,
            model_abi=w._bank_identity(bank, dict(layout_id=bank["layout"]["id"])),
            observation=dict(id=w.OBSERVATION, size=636, hold_slots=8),
            controller=dict(id="fake_task_controller"), network_contract=dict(family="fake_H8"),
            reward_spec=w._pure().reward.spec(controller, "contact_adoption" in bank),
            GPU_source_preparation_intervals=nworld*1250)
        if controller == "task_space_brake":
            self.contracts["controller"] = w._pure().brake.controller_contract(self.contracts["controller"])
        if "edge_probe" in bank:
            self.contracts["edge_qualification"] = dict(both_epochs=True, minimum_band_fraction=.70,
                minimum_signed_normalized_centroid=.5, minimum_sole_load_BW=.15, all_four_supports=True,
                sustained_s=.5, first_sample_elapsed_s=0., yaw_criterion=False,
                independent_of_rest_task_success=True, body_weight_N=bank["edge_probe"]["minimum_load_N"]/.15)

    def _make_state(self, indices, keys, episodes, prepared):
        q = np.asarray([self.starts[int(i)]["qpos"] for i in indices])
        n = self.nworld
        points = np.zeros((n, 6, 3))
        metrics = dict(actor_bounds_min_world_m=np.full((n, 3), -2.),
            actor_bounds_max_world_m=np.full((n, 3), 2.), landmarks_world_m=points,
            source_window_s=np.zeros(n), task_window_s=np.zeros(n),
            active_contacts=np.ones((n, 4), bool), contact_forces=np.ones((n, 4, 3)),
            phase=np.zeros(n, int), controlled=np.zeros(n, bool),
            applied_support_valid=np.zeros(n, bool), endpoint_support_valid=np.zeros(n, bool),
            target_reference_feasible=np.zeros(n, bool), applied_target_reference_feasible=np.zeros(n, bool),
            endpoint_target_reference_feasible=np.zeros(n, bool),
            root_region_outside_distance_m=np.zeros(n), reach_excess_m=np.zeros(n),
            root_goal_delta_m=np.zeros((n, 3)), root_half_size_m=np.zeros((n, 3)), root_region_required=np.zeros(n, bool),
            applied_root_region_inside=np.ones(n, bool), endpoint_root_region_inside=np.ones(n, bool))
        if "edge_probe" in self.bank:
            metrics.update(edge_window_s=np.zeros(n), edge_min_sole_load_N=np.zeros(n),
                edge_fraction_min=np.zeros(n), edge_centroid_min=np.zeros(n),
                edge_sample_valid=np.zeros(n, bool), edge_qualified=np.zeros(n, bool))
        return State(Data(q, np.zeros((n, 31)), np.zeros((n, 25)), np.zeros((n, 8), bool)),
            metrics, np.zeros(n, bool), np.zeros(n, int), np.zeros(n, bool), np.zeros(n, int),
            np.zeros((n, 636)), np.asarray(indices))

    def step(self, state, action):
        assert action.shape == (self.nworld, self.action_size)
        assert np.any(~state.done), "No evaluation step may be called for an all-terminal batch"
        self.step_calls += 1
        q = state.data.qpos.copy()
        q[:, :3] += action[:, :3]*np.asarray([.025, .015, .02])*.02
        ticks = state.ticks+10
        done = ticks >= 6000
        if self.early_world:
            done[0] = ticks[0] >= 400
        if self.terminal_ticks is not None:
            done = ticks >= self.terminal_ticks
        metrics = {k: v.copy() for k, v in state.metrics.items()}
        metrics["source_window_s"] = ticks*.002
        metrics["task_window_s"] = ticks*.002
        metrics["controlled"] |= np.any(action != 0, axis=1)
        metrics["landmarks_world_m"][:, :, 0] = q[:, 0, None]
        for key in ("applied_support_valid", "endpoint_support_valid", "target_reference_feasible",
                "applied_target_reference_feasible", "endpoint_target_reference_feasible"):
            metrics[key][:] = True
        return state._replace(data=state.data._replace(qpos=q), metrics=metrics, ticks=ticks, done=done,
            failure=np.where(done, self.terminal_failure, 0))

    def _select(self, mask, candidate, previous):
        def select(a, b):
            return np.where(mask.reshape((self.nworld,)+(1,)*(a.ndim-1)), b, a)
        return State(Data(*(select(a, b) for a, b in zip(candidate.data, previous.data))),
            {k: select(v, previous.metrics[k]) for k, v in candidate.metrics.items()},
            *(select(getattr(candidate, key), getattr(previous, key)) for key in State._fields[2:]))

    def metric_summary(self, state):
        result = []
        for i in range(self.nworld):
            task = self.tasks[i % len(self.tasks)]
            success = task["operation"] == "rest" or bool(state.metrics["controlled"][i])
            if task["root_region"] is not None:
                success &= bool(np.all(np.abs(state.data.qpos[i, :3]-task["root_region"]["center_m3"])
                    <= task["root_region"]["half_size_m3"]))
            result.append(dict(world=i, start_id=self.starts[int(state.start_index[i])]["id"], task=task,
                task_id=self.task_ids[i % len(self.task_ids)], done=bool(state.done[i]), failure=int(state.failure[i]),
                operational_abort=False, actual_duration_s=float(state.ticks[i]*.002),
                completed_horizon=bool(state.ticks[i] >= 6000), physical_valid=int(state.failure[i]) in (0, 14),
                task_success=bool(success and state.done[i] and state.failure[i] == 0),
                valid_support_fraction=1., **{k: v[i].tolist() for k, v in state.metrics.items()}))
        return result


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(builtins, "__import__", side_effect=guarded_import))
        self.enterContext(patch.object(sqlite3, "connect", side_effect=AssertionError("No SQL")))
        self.api = w._pure()
        layout = self.api.layout
        rows = []
        for side, sign in (("left", -1), ("right", 1)):
            for kind in ("hand", "foot"):
                hand = kind == "hand"
                rows.append(dict(id=side+"_"+kind, source_type="HOLD",
                    position=[sign*(.21 if hand else .1275), -.0200000000000001 if hand else -.08020900832475575,
                        1.4775491327752097 if hand else .2389562905999085],
                    normal=[0., -1., 0.] if hand else [0., -.9659258262890684, -.2588190451025208],
                    friction=.9, affordances=["GRASP" if hand else "STEP"], radius=.02 if hand else .06,
                    half_size=None if hand else [.06, .075, .03], grip_quality=1.))
        source_scene = dict(coordinate_system="right-handed: x lateral, y into wall, z up; metres", scale=1.,
            walls=[dict(id="resting_wall", center=[0., .05, 1.5], size=[1.15, .05, 1.5], normal=[0., -1., 0.], friction=.9)],
            contact_regions=rows, start_configuration={l: l.lower() for l in self.api.task.LIMBS}, goal_regions=[],
            metadata=dict(campaign_fixture="symmetric_slope15", layout_id="resting_symmetric_v1",
                scope="Geometry only; forces and effort unmeasured"))
        source_hash = layout.contract()["foundation"]["source_bank_sha256"]
        seed = [0.]*32
        seed[3] = 1.
        seed[:3] = next(task["root_region"]["center_m3"] for task in layout.contract()["tasks"] if task["id"] == "A_rest")
        source = dict(fixture_metadata=dict(scene=source_scene, seed_qpos=seed))
        self.enterContext(patch.object(layout, "_foundation", return_value=(source, source_hash)))
        proposed = layout.layout_candidate(source_scene)
        scene = proposed["scene"]
        profile = layout.ClimberProfile("baseline").to_dict()
        xml = layout._model_xml(layout._scene(scene), layout.ClimberProfile(**profile))
        digest = w.hashlib.sha256(xml.encode()).hexdigest()
        identity = {k: proposed[k] for k in ("id", "partition", "geometry_id")}
        metadata = dict(fixture=layout.FIXTURE, scene=scene, profile=profile, mjcf_xml=xml,
            model_xml_sha256=digest, profile_sha256=w._digest(profile), seed_qpos=seed,
            source_bank=layout.contract()["foundation"]["source_bank"], source_bank_sha256=source_hash,
            source_four=source_scene["contact_regions"], layout_metadata=proposed["layout_metadata"],
            physical_validated=False, native_steps=0)
        starts = []
        for i, (family, split) in enumerate((("nominal", "train"), ("offset", "train"), ("heldout", "heldout"))):
            q = list(seed)
            q[2] += i*.02
            starts.append(dict(id="fake_"+family, family=family, split=split, qpos=q,
                preload=[0.]*25, stance_feedforward=[0.]*25, contacts=scene["start_configuration"],
                physical_validated=False, physical_qualified=False, role="unoptimized_ppo_start"))
        self.bank = dict(schema="contact_task_bank_v1", fixture=layout.FIXTURE, layout=identity,
            fixture_metadata=metadata, model_xml_sha256=digest, physical_parameters=profile,
            controller=layout.contract()["controller"], starts=starts, physical_qualified=False,
            tasks=layout._tasks(scene, identity, digest, w._digest(profile)))
        self.temp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.c = dict(operation="validate", mode="gpu_validate", nworld=6, seed=7,
            controller="task_space", fixture=layout.FIXTURE, layout_id="movement_anchor", layout_seed=None,
            task_list=[self.task()], decisions=600, updates=0, horizon=64, phase="anchor",
            quota_contract="task_driven_support_quota_v1", quota_version=1)
        self.budget = S(check=Mock(), job=dict(id="current", config=self.c, output=str(self.root),
            runtime_cap_s=2000., quota=dict(policy_decisions=32*600*6, optimizer_updates=0)),
            actual=dict(policy_decisions=0, optimizer_updates=0), _started_clock=100.)
        self.budget.charge = lambda key, amount=1: self.budget.actual.__setitem__(key, self.budget.actual[key]+amount)
        self.enterContext(patch.object(w.time, "clock_gettime", return_value=100.))
        self.jobs = {}
        self.supervisor = S(directory=self.root, get=lambda identity: self.jobs[identity], integrity=Mock(),
            authorization_id="macro2-task-driven-support-v1", worker_module="scripts.contact_task_worker",
            status=lambda: dict(halt_reason=None, jobs=list(self.jobs.values())))

    def task(self, op="rest", moving=0):
        limb = None if op == "rest" else self.api.task.LIMBS[moving]
        contacts = dict(self.bank["fixture_metadata"]["scene"]["start_configuration"])
        desired = dict(contacts)
        if op == "transfer":
            desired[limb] = self.api.layout.TARGETS[limb]
        if op == "release":
            del desired[limb]
        return self.api.task.validate_task(dict(schema="contact_task_v1", id=op+str(moving), operation=op,
            moving_limb=limb, target_hold=self.api.layout.TARGETS[limb] if limb else None,
            source_contacts=contacts, required_during=[l for l in contacts if op not in ("release", "transfer") or l != limb],
            desired_after=desired, desired_force_ratio=.5 if op == "unload" else 0. if op == "release" else 1.,
            stable_window_s=.5, target_tolerance_m=.01, target_landing_required=op == "transfer"))

    def feedback(self, n=1):
        commands = np.zeros((n, 9))
        commands[:, 7] = 1.
        return dict(commands=commands, cold_root_position=np.zeros((n, 3)), root_position=np.zeros((n, 3)),
            reference_rate_max=np.zeros(n), selected_load_N=np.full(n, 100.), selected_load_ratio=np.ones(n),
            required_support_valid=np.ones(n, bool), stable=np.ones(n, bool), source_window_s=np.ones(n),
            released=np.zeros(n, bool), landed=np.zeros(n, bool), target_distance=np.ones(n),
            selected_attached=np.ones(n, bool), task_window_s=np.zeros(n), moving_limb_points=np.zeros((n, 4, 3)),
            target_reference_feasible=np.ones(n, bool))

    def producer(self, mode="pose_opt", operation="author", artifacts=None):
        identity = operation+"_producer"
        output = self.root/identity
        output.mkdir()
        for name, value in (artifacts or {"bank.json": self.bank}).items():
            w._write(output/name, value)
        job = dict(id=identity, state="succeeded", output=str(output), config=dict(mode=mode, operation=operation),
            details=dict(files={p.name: w._sha(p) for p in output.iterdir()}))
        sealed_receipts(job)
        supervisor = S(directory=self.root, get=lambda identity: job, integrity=Mock())
        return job, supervisor

    def sealed_checkpoint(self, identity, contract=None, spec=None, bc_attempts=0, weight=0.):
        output = self.root/identity
        output.mkdir()
        if contract is None:
            contract = w.binding(FakeEnv(6, self.bank, [self.task()]))
        history = dict(teacher_free=True, trained_geometry_ids=[], jobs=[],
            qualification_history=[] if spec is None else [dict(binding=spec)])
        manifest = numeric_checkpoint(output/"checkpoint", contract, history, bc_attempts=bc_attempts, weight=weight)
        job = dict(id=identity, state="succeeded", output=str(output),
            config=dict(mode="gpu_train", operation="train", controller=manifest["contracts"]["action"]["interface"]), details=dict(files={
                "checkpoint/"+name: w._sha(output/"checkpoint"/name) for name in ("state.npz", "manifest.json")}))
        return sealed_receipts(job), manifest

    def sealed_packet(self, identity, source_job, manifest, spec):
        output = self.root/identity
        output.mkdir()
        config = self.c | dict(operation="export", mode="pose_opt", prior_job=source_job["id"], prior_checkpoint="checkpoint")
        original = self.budget.job.copy()
        self.budget.job.update(id=identity, config=config, output=str(output))
        try:
            w._prior_packet(config, self.budget, output, (Path(source_job["output"])/"checkpoint", manifest), spec)
        finally:
            self.budget.job = original
        return sealed_receipts(dict(id=identity, state="succeeded", output=str(output), config=config, details=dict(files={
            name: w._sha(output/name) for name in ("frozen-prior.json", "frozen-prior.npz")})))

    def edge_bank(self):
        bank = deepcopy(self.bank)
        bank["edge_source_bank"] = deepcopy(self.bank)
        start = deepcopy(bank["starts"][0])
        start["id"] = "edge_left_foot_medial_5"
        start["qpos"][10] += .001
        bank["starts"] = [start]
        bank["fixture_metadata"]["seed_qpos"] = list(start["qpos"])
        bank["edge_probe"] = self.api.edge.probe_spec("LEFT_FOOT", "medial", 5)
        model = self.api.layout.make_fixture(self.bank)[0]
        bank["edge_probe"]["minimum_load_N"] = .15*model.body_subtreemass[0]*np.linalg.norm(model.opt.gravity)
        return bank

    def layout_bank(self, layout_id):
        layout = self.api.layout
        foundation = layout._foundation()[0]
        candidate = layout.layout_candidate(foundation["fixture_metadata"]["scene"], layout_id)
        bank = deepcopy(self.bank)
        bank["layout"] = {key: candidate[key] for key in ("id", "partition", "geometry_id")}
        metadata = bank["fixture_metadata"]
        metadata.update(scene=candidate["scene"], layout_metadata=candidate["layout_metadata"],
            source_four=candidate["scene"]["contact_regions"][:4])
        shift = candidate["layout_metadata"]["root_height_shift_m"]
        for index, start in enumerate(bank["starts"]):
            start["qpos"][:3] = foundation["fixture_metadata"]["seed_qpos"][:3]
            start["qpos"][2] += shift+index*.02
            start["id"] = layout_id+"_"+start["family"]
            if bank["layout"]["partition"] != "train":
                start["split"] = bank["layout"]["partition"]
        metadata["seed_qpos"] = list(bank["starts"][0]["qpos"])
        metadata["mjcf_xml"] = layout._model_xml(layout._scene(metadata["scene"]), layout.ClimberProfile(**metadata["profile"]))
        bank["model_xml_sha256"] = metadata["model_xml_sha256"] = w.hashlib.sha256(metadata["mjcf_xml"].encode()).hexdigest()
        bank["tasks"] = layout._tasks(metadata["scene"], bank["layout"], bank["model_xml_sha256"], metadata["profile_sha256"])
        w._bank_identity(bank, dict(layout_id=layout_id))
        return bank

    def seal_job(self, identity, config, artifacts):
        directory = self.root/identity
        directory.mkdir(exist_ok=True)
        for name, value in artifacts.items():
            if isinstance(value, bytes):
                with (directory/name).open("xb") as stream:
                    stream.write(value)
            else:
                w._write(directory/name, value)
        job = dict(id=identity, state="succeeded", config=config, output=str(directory),
            sources=w._physical_sources() | {"configs/macro2_contact_task_layouts_v1.json": w._sha(self.api.layout.CONTRACT)},
            details=dict(files={name: w._sha(directory/name) for name in artifacts}))
        sealed_receipts(job)
        self.jobs[identity] = job
        return job

    def qualify_bank(self, identity, bank, tasks):
        assigned = tasks if len(tasks) == 1 else [tasks[i % len(tasks)] for i in range(6)]
        config = self.c | dict(operation="validate", mode="gpu_validate", layout_id=bank["layout"]["id"], task_list=assigned)
        _, spec = w._spec(config, bank)
        combined = {}
        for task in spec["tasks"]:
            env = FakeEnv(6, bank, [task])
            with patch.object(w, "_positive", return_value=lambda state: np.broadcast_to(np.r_[np.full(9, .1), np.zeros(17)], (6, 26))):
                trials, _ = w._trials(backend(), env, config | dict(task_list=[task]), spec, self.budget, {})
            for arm, trial in trials.items():
                combined.setdefault(arm, dict(metrics=[], status=dict(complete=True, cooperative_headroom_stop=False)))["metrics"].extend(trial["metrics"])
        qualification = w._qualification(spec, bank, combined)
        self.assertTrue(qualification["training_gate"])
        accepted = dict(bank, task_qualification=qualification, training_gate=True,
            physical_signature_sha256=spec["physical_signature_sha256"])
        self.seal_job(identity, config, {"validated-bank.json": accepted, "qualification.json": qualification})
        self.budget.actual["policy_decisions"] = 0
        return accepted, spec, qualification

    def native_witnesses(self, bank_job, bank, tasks, *, failed=None):
        result = []
        for task in tasks:
            task_id = self.api.task.bind_task(task, bank["fixture_metadata"]["scene"])["task_id"]
            for candidate, start in enumerate(bank["starts"]):
                identity = f"native-{len(self.jobs)}"
                config = self.c | dict(operation="native", mode="native_qual", bank_job=bank_job,
                    layout_id=bank["layout"]["id"], task_list=[task], candidate=candidate,
                    native_control="positive", horizon_s=12.)
                ok = failed != (start["id"], task_id)
                evidence = dict(valid=True, stable=True, ready=True, task_qualified=ok, task_window_s=1.,
                    applied_target_reference_feasible=True, endpoint_target_reference_feasible=True,
                    applied_root_region_inside=True, endpoint_root_region_inside=True)
                event = task["context"].get("completion_mode") == "event"
                steps = 251 if event else 6000
                report = dict(complete=True, status=("TASK_SUCCESS" if event else "HORIZON") if ok else "PHYSICAL_FAILURE", physical_valid=ok,
                    physical_signature_sha256=w._physical_signature(bank),
                    task_success=ok, success=ok, task=task, task_id=task_id, start_id=start["id"], candidate=candidate,
                    cold_qpos=start["qpos"], geometry_id=bank["layout"]["geometry_id"],
                    model_sha256=bank["model_xml_sha256"], profile_sha256=bank["fixture_metadata"]["profile_sha256"],
                    control="positive", edge_probe=None, horizon_s=12., actual_task_duration_s=steps*.002,
                    learned_inference=False, policy_inference_calls=0,
                    controller=dict(writes_root_data=False, injects_reactions=False),
                    native_intervals=1250+steps, integrated_intervals=1250+steps, actual_counters=dict(native_intervals=1250+steps),
                    source_preparation_intervals=1250, task_intervals=steps,
                    source_preparation=dict(task_qualified=True, task_window_s=1.), evidence=evidence)
                result.append(self.seal_job(identity, config, {"qualification.json": report}))
        return result

    def evidence_job(self, identity, bank_job, checkpoint_job, tasks, *, failures=0, seed=7):
        source = self.jobs[bank_job]
        bank = w._read(Path(source["output"])/"validated-bank.json")
        config = self.c | dict(operation="evaluate", mode="gpu_eval", phase="validation", seed=seed,
            bank_job=bank_job, layout_id=bank["layout"]["id"], checkpoint_job=checkpoint_job, checkpoint="checkpoint",
            task_list=tasks if len(tasks) == 1 else [tasks[i % len(tasks)] for i in range(6)])
        directory = self.root/identity
        directory.mkdir()
        class EvidenceEnv(FakeEnv):
            def step(self, state, action):
                after = super().step(state, action)
                bad = after.done & (np.arange(self.nworld) < failures) & (action[:, 0] > .15)
                return after._replace(failure=np.where(bad, 13, after.failure))
        b = backend()
        b.Env = EvidenceEnv
        b.g = S(infer=lambda *args, **kwargs: np.broadcast_to(np.r_[np.full(9, .2), np.zeros(17)], (6, 26)))
        with patch.object(w, "_device", return_value=b), patch.object(w, "_load_learner", return_value=(None, None, {})), \
                patch.object(w, "_positive", return_value=lambda state: np.broadcast_to(np.r_[np.full(9, .1), np.zeros(17)], (6, 26))):
            w._gpu(config, self.budget, directory, self.supervisor)
        names = ("evaluation.json", "traces.npz", "model.xml", "preparation.json")
        self.jobs[identity] = sealed_receipts(dict(id=identity, state="succeeded", config=config, output=str(directory),
            details=dict(files={name: w._sha(directory/name) for name in names})))
        self.budget.actual["policy_decisions"] = 0
        return self.jobs[identity]

    def competence_fixture(self, *, second_seen=True, failures=0):
        tasks = [self.task("unload", i) for i in (0, 1)]
        banks, specs, qualifications = {}, {}, {}
        for layout in ("movement_anchor", "hand_lateral", "validation_support"):
            banks[layout], specs[layout], qualifications[layout] = self.qualify_bank("bank-"+layout, self.layout_bank(layout), tasks)
            if layout != "validation_support":
                self.native_witnesses("bank-"+layout, banks[layout], tasks)
        actor, manifest = self.sealed_checkpoint("actor", spec=specs["movement_anchor"])
        manifest["curriculum"]["trained_geometry_ids"] = [banks[key]["layout"]["geometry_id"] for key in ("movement_anchor", "hand_lateral")]
        manifest["curriculum"]["qualification_history"] = [dict(bank_job="bank-"+key,
            binding=specs[key], qualification_sha256=w._digest(qualifications[key])) for key in ("movement_anchor", "hand_lateral")]
        path = Path(actor["output"])/"checkpoint/manifest.json"
        path.unlink()
        w._write(path, manifest)
        actor["details"]["files"]["checkpoint/manifest.json"] = w._sha(path)
        self.jobs["actor"] = actor
        self.evidence_job("seen-anchor", "bank-movement_anchor", "actor", tasks, failures=failures)
        if second_seen:
            self.evidence_job("seen-lateral", "bank-hand_lateral", "actor", tasks, failures=failures)
        self.evidence_job("unseen-validation", "bank-validation_support", "actor", tasks, failures=failures)
        c = self.c | dict(operation="train", mode="gpu_train", phase="layout_family", updates=1,
            bank_job="bank-hand_lateral", layout_id="hand_lateral", task_list=tasks*3,
            checkpoint_job="actor", checkpoint="checkpoint", trace_job="unseen-validation")
        checkpoint = w._checkpoint(c, self.supervisor)
        return c, checkpoint, banks, specs

    def rewrite_artifact(self, job_id, name, mutate):
        job = self.jobs[job_id]
        path = Path(job["output"])/name
        value = w._read(path)
        mutate(value)
        path.unlink()
        w._write(path, value)
        job["details"]["files"][name] = w._sha(path)

    def test_strict_fake_bank_preflight_and_no_backend(self):
        self.assertEqual(w._bank_identity(self.bank, self.c), dict(nq=32, nv=31, nu=25, neq=8))
        for mutate in (lambda b: b["fixture_metadata"]["scene"]["contact_regions"][4]["position"].__setitem__(0, 9.),
                lambda b: b["starts"][1].__setitem__("qpos", b["starts"][0]["qpos"]),
                lambda b: b.__setitem__("model_xml_sha256", "0"*64),
                lambda b: b["fixture_metadata"].__setitem__("profile_sha256", "0"*64)):
            bank = deepcopy(self.bank)
            mutate(bank)
            with self.assertRaises(ValueError):
                w._bank_identity(bank, self.c)

    def test_brake_binding_preflight_and_checkpoint_are_explicit_not_carrier_shape_only(self):
        normal = w.binding(FakeEnv(6, self.bank, [self.task()]))
        contract = w.binding(FakeEnv(6, self.bank, [self.task()], controller="task_space_brake"))
        self.assertEqual(contract, self.api.brake.initializer_contract(normal))
        config = self.c | dict(controller="task_space_brake")
        self.assertEqual(w._preflight(config, self.bank, self.budget)[1]["controller"], "task_space_brake")
        job, manifest = self.sealed_checkpoint("brake-actor", contract=contract)
        self.jobs[job["id"]] = job
        request = config | dict(checkpoint_job=job["id"], checkpoint="checkpoint")
        self.assertEqual(w._checkpoint(request, self.supervisor, contract)[1], manifest)
        with self.assertRaisesRegex(ValueError, "636 checkpoint"):
            w._checkpoint(request | dict(controller="task_space"), self.supervisor)
        old, _ = self.sealed_checkpoint("old-nine-actor", contract=normal)
        self.jobs[old["id"]] = old
        with self.assertRaisesRegex(ValueError, "636 checkpoint"):
            w._checkpoint(request | dict(checkpoint_job=old["id"]), self.supervisor)
        for change in (dict(id=w.ABI), dict(active_actions=9), dict(environment_size=9), dict(inactive_carrier="ignored")):
            modified = deepcopy(manifest)
            modified["contracts"]["action"].update(change)
            with patch.object(w, "_read", return_value=modified), self.assertRaisesRegex(ValueError, "636 checkpoint"):
                w._checkpoint(request, self.supervisor)
        sources = w._physical_sources()
        self.assertIn("src/boulder_v1/contact_task_brake.py", sources)

    def test_brake_initializer_bridge_requires_explicit_owner_then_exact_reverified_restore(self):
        contract = w.binding(FakeEnv(6, self.bank, [self.task()], controller="task_space_brake"))
        manifest = dict(contracts=contract, curriculum=dict(teacher_free=True, qualification_history=[],
            jobs=[], trained_geometry_ids=[], data_initializer=dict(kind="explicit_9_to_10_brake_initialization")))
        checkpoint = (self.root/"initializer"/"checkpoint-brake", manifest)
        request = self.c | dict(controller="task_space_brake", checkpoint_job="initializer", checkpoint="checkpoint-brake", operation="train")
        self.supervisor.authorization_id = "macro2-research-mode-v2"
        self.jobs["initializer"] = dict(config=dict(operation="initialize_brake"))
        owner = ModuleType("scripts.research_import")
        owner.initialized_brake_checkpoint = Mock(return_value=checkpoint)
        with patch.dict(sys.modules, {owner.__name__: owner}):
            self.assertEqual(w._checkpoint(request, self.supervisor, contract), checkpoint)
        owner.initialized_brake_checkpoint.assert_called_once_with(request, self.supervisor, contract, purpose="train")
        cfg = S(**w._ppo_profile(10))
        learner = S(_fields=("bc_attempts",), bc_attempts=0)
        b = S(g=S(PPOConfig=lambda **kw: S(**kw), load_checkpoint=Mock(return_value=(learner, cfg, manifest))))
        with patch.object(w, "_checkpoint", return_value=checkpoint) as check:
            actual = w._load_learner(b, request, contract, checkpoint, supervisor=self.supervisor)
        self.assertEqual(actual[2], manifest["curriculum"])
        self.assertIsNot(actual[2], manifest["curriculum"])
        check.assert_called_once_with(request, self.supervisor, contract)
        with patch.object(w, "_checkpoint", return_value=(checkpoint[0], manifest | dict(changed=True))), \
                self.assertRaisesRegex(ValueError, "changed before exact learner restore"):
            w._load_learner(b, request, contract, checkpoint, supervisor=self.supervisor)

    def test_initial_hand_and_foot_categories_are_independent_and_geometry_specific(self):
        for layout, limbs in (("movement_anchor", (0, 1)), ("asymmetric", (2, 3))):
            bank = self.layout_bank(layout)
            for operation in ("prepare", "unload", "release", "transfer"):
                for limb in limbs:
                    with self.subTest(layout=layout, operation=operation, limb=limb):
                        c = self.c | dict(operation="train", mode="gpu_train", updates=1, layout_id=layout,
                            task_list=[self.task(operation, limb)])
                        self.assertEqual(w._preflight(c, bank, self.budget)[0][0]["moving_limb"], self.api.task.LIMBS[limb])
            with self.assertRaisesRegex(ValueError, "category"):
                wrong = 2 if layout == "movement_anchor" else 0
                w._preflight(c | dict(task_list=[self.task("transfer", wrong)]), bank, self.budget)
        for layout in ("hand_lateral", "validation_support", "test_support"):
            with self.subTest(layout=layout), self.assertRaises(ValueError):
                w._preflight(self.c | dict(operation="train", updates=1, layout_id=layout), self.layout_bank(layout), self.budget)

    def test_layout_root_regions_and_nn_family_allow_predeclared_qualified_geometry_changes(self):
        contracts = []
        geometries = set()
        for layout in ("movement_anchor", "hand_lateral", "asymmetric", "validation_support", "test_support"):
            bank = self.layout_bank(layout)
            rest = next(task for task in bank["tasks"] if task["operation"] == "rest")
            w._spec(self.c | dict(layout_id=layout, task_list=[rest]), bank)
            np.testing.assert_array_equal(rest["root_region"]["center_m3"], bank["fixture_metadata"]["seed_qpos"][:3])
            contracts.append(w.binding(FakeEnv(6, bank, [rest])))
            geometries.add(bank["layout"]["geometry_id"])
        self.assertEqual(len(geometries), 5)
        self.assertTrue(all(contract == contracts[0] for contract in contracts))
        self.assertNotIn("model_xml_sha256", json.dumps(contracts[0]))

    def test_foot_initial_training_needs_native_and_gpu_every_source_before_device(self):
        tasks = [self.task("transfer", 2)]
        bank, spec, _ = self.qualify_bank("foot-bank", self.layout_bank("asymmetric"), tasks)
        c = self.c | dict(operation="train", mode="gpu_train", updates=1, layout_id="asymmetric",
            bank_job="foot-bank", task_list=tasks)
        with patch.object(w, "_device", side_effect=AssertionError("No device without both physical qualifications")):
            with self.assertRaisesRegex(ValueError, "Native AND GPU"):
                w._gpu(c, self.budget, self.root, self.supervisor)
        self.native_witnesses("foot-bank", bank, tasks)
        proof = w._native_admission(c, bank, spec, self.supervisor, self.budget)
        self.assertEqual(len(proof), 3)
        self.assertTrue(all(row["qualified"] for row in proof))
        with patch.object(w, "_headroom", return_value=False), patch.object(w, "_device", side_effect=AssertionError("No execution")):
            self.assertEqual(w._gpu(c, self.budget, self.root, self.supervisor)["status"], "COOPERATIVE_STOP")
        actor, _ = self.sealed_checkpoint("compatible-initial")
        self.jobs[actor["id"]] = actor
        with patch.object(w, "_headroom", return_value=False), patch.object(w, "_device", side_effect=AssertionError("No execution")):
            resumed = c | dict(checkpoint_job=actor["id"], checkpoint="checkpoint")
            self.assertEqual(w._gpu(resumed, self.budget, self.root, self.supervisor)["status"], "COOPERATIVE_STOP")
        failed = (bank["starts"][1]["id"], spec["task_ids"][0])
        self.native_witnesses("foot-bank", bank, tasks, failed=failed)
        with self.assertRaisesRegex(ValueError, "missing or failed"):
            w._native_admission(c, bank, spec, self.supervisor, self.budget)

    def test_event_native_admission_requires_explicit_success_integer_clock_and_all_current_rows(self):
        tasks = [self.task("prepare") | dict(context=dict(completion_mode="event", positive_controller="fraction_v1"))]
        bank, spec, _ = self.qualify_bank("event-bank", self.bank, tasks)
        jobs = self.native_witnesses("event-bank", bank, tasks)
        c = self.c | dict(bank_job="event-bank", task_list=tasks)
        self.assertEqual(len(w._native_admission(c, bank, spec, self.supervisor, self.budget)), 3)
        job = jobs[0]
        original = w._read(Path(job["output"])/"qualification.json")
        mutations = [dict(status="HORIZON"), dict(status="PHYSICAL_FAILURE"), dict(success=False),
            dict(actual_task_duration_s=0.), dict(actual_task_duration_s=12.002), dict(actual_task_duration_s=.503),
            dict(task_intervals=251.), dict(native_intervals=1502), dict(source_preparation_intervals=1249),
            dict(actual_counters=dict(native_intervals=1502)), dict(evidence=dict(original["evidence"], task_qualified=False)),
            dict(evidence=dict(original["evidence"], endpoint_target_reference_feasible=False)),
            dict(source_preparation=dict(task_qualified=False, task_window_s=1.))]
        for change in mutations:
            with self.subTest(change=change):
                self.rewrite_artifact(job["id"], "qualification.json", lambda r: r.update(original | change))
                with self.assertRaisesRegex(ValueError, "missing or failed"):
                    w._native_admission(c, bank, spec, self.supervisor, self.budget)
        self.rewrite_artifact(job["id"], "qualification.json", lambda r: r.update(original))
        failed = (bank["starts"][1]["id"], spec["task_ids"][0])
        self.native_witnesses("event-bank", bank, tasks, failed=failed)
        with self.assertRaisesRegex(ValueError, "missing or failed"):
            w._native_admission(c, bank, spec, self.supervisor, self.budget)

    def test_event_prepare_easy_baselines_need_another_nontrivial_start_and_every_positive(self):
        task = self.task("prepare") | dict(context=dict(completion_mode="event"))
        _, spec, report = self.qualify_bank("event-easy", self.bank, [task])
        trials = deepcopy(report["trials"])
        for row in trials["zero"]["metrics"][:2]:
            row.update(task_success=True, actual_duration_s=.502, completed_horizon=False)
        accepted = w._qualification(spec, self.bank, trials)
        self.assertTrue(accepted["training_gate"])
        self.assertTrue(accepted["source_evidence"][0]["easy_baseline"])
        self.assertFalse(accepted["source_evidence"][0]["nontrivial"])
        bad = deepcopy(trials)
        bad["positive"]["metrics"][-1]["physical_valid"] = False
        self.assertFalse(w._qualification(spec, self.bank, bad)["training_gate"])
        for row in trials["zero"]["metrics"]:
            row["task_success"] = True
        self.assertFalse(w._qualification(spec, self.bank, trials)["training_gate"])
        legacy = self.task("prepare")
        _, legacy_spec, legacy_report = self.qualify_bank("legacy-easy", self.bank, [legacy])
        legacy_report["trials"]["zero"]["metrics"][0]["task_success"] = True
        self.assertFalse(w._qualification(legacy_spec, self.bank, legacy_report["trials"])["training_gate"])

    def test_research_layout_family_skips_only_learned_competence_with_source_receipts(self):
        tasks = [self.task("unload")]
        bank, spec, qualification = self.qualify_bank("research-family", self.layout_bank("hand_lateral"), tasks)
        self.native_witnesses("research-family", bank, tasks)
        c = self.c | dict(operation="train", mode="gpu_train", updates=1, phase="layout_family",
            bank_job="research-family", layout_id="hand_lateral", task_list=tasks)
        self.supervisor.authorization_id = "macro2-research-mode-v1"
        self.supervisor.rules = dict(schema="research_local_v1")
        b = backend()
        b.Env = lambda **kwargs: S(**FakeEnv(**kwargs).__dict__, validate_preparation=Mock())
        with patch.object(w, "_device", return_value=b), patch.object(w, "_train", side_effect=lambda *a: a[-1]), \
                patch.object(w, "_competence_gate", side_effect=AssertionError("No Research learned gate")):
            proof = w._gpu(c, self.budget, self.root, self.supervisor)
        self.assertEqual(proof["admission"], "phys_only_research")
        self.assertEqual(proof["qualification_sha256"], w._digest(qualification))
        self.assertEqual(proof["physical_signature_sha256"], spec["physical_signature_sha256"])
        self.assertEqual(len(proof["native_witnesses"]), 3)
        self.supervisor.rules["schema"] = "strict_old_schema"
        with patch.object(w, "_device", side_effect=AssertionError("No device")), \
                self.assertRaisesRegex(ValueError, "checkpoint and trace_job"):
            w._gpu(c, self.budget, self.root, self.supervisor)

    def test_native_protocol_fingerprint_includes_native_owner_and_all_common_sources(self):
        sources = w._physical_sources()
        required = {"scripts/contact_task_worker.py", "scripts/contact_task_native.py",
            "src/boulder_v1/contact_task_control.py", "src/boulder_v1/contact_task_posture.py",
            "src/boulder_v1/gpu_contact_task_env.py", "src/boulder_v1/gpu_env.py", "src/boulder_v1/gpu_support.py"}
        self.assertTrue(required | set(NATIVE_SOURCES) | set(w.REQUIREMENTS) <= sources.keys())
        original = w._physical_signature(self.bank)
        _, spec = w._spec(self.c, self.bank)
        sha = w._sha
        for name in (*NATIVE_SOURCES, *w.REQUIREMENTS):
            def changed(path):
                return "0"*64 if Path(path) == w.ROOT/name else sha(path)
            with self.subTest(source=name), patch.object(w, "_sha", side_effect=changed):
                self.assertNotEqual(w._physical_signature(self.bank), original)
                with self.assertRaisesRegex(ValueError, "fresh GPU qualification"):
                    w._native_admission(self.c, self.bank, spec, self.supervisor, self.budget)

    def test_each_native_dependency_epoch_is_skipped_but_never_requalifies_old_proofs(self):
        tasks = [self.task("transfer", 2)]
        bank, spec, _ = self.qualify_bank("foot-bank", self.layout_bank("asymmetric"), tasks)
        old = self.native_witnesses("foot-bank", bank, tasks)
        current = self.native_witnesses("foot-bank", bank, tasks)
        c = self.c | dict(operation="train", mode="gpu_train", updates=1, layout_id="asymmetric",
            bank_job="foot-bank", task_list=tasks)
        producer = w._producer
        for name in NATIVE_SOURCES:
            for job in old:
                job["sources"][name] = "0"*64
            def current_only(owner, identity, *args):
                self.assertNotIn(identity, {job["id"] for job in old})
                return producer(owner, identity, *args)
            with self.subTest(source=name), patch.object(w, "_producer", side_effect=current_only):
                rows = w._native_admission(c, bank, spec, self.supervisor, self.budget)
                self.assertEqual({row["job"] for row in rows}, {job["id"] for job in current})
                with patch.object(self.supervisor, "status", return_value=dict(halt_reason=None, jobs=old)):
                    with self.assertRaisesRegex(ValueError, "missing or failed"):
                        w._native_admission(c, bank, spec, self.supervisor, self.budget)
            for job in old:
                job["sources"][name] = w._physical_sources()[name]

    def test_current_native_malformed_or_tampered_receipt_is_a_hard_violation(self):
        tasks = [self.task("transfer", 2)]
        bank, spec, _ = self.qualify_bank("foot-bank", self.layout_bank("asymmetric"), tasks)
        current = self.native_witnesses("foot-bank", bank, tasks)
        job = current[0]
        path = Path(job["output"])/"qualification.json"
        for raw, reseal in ((b"tampered", False), (b"not JSON", True), (b"[]", True)):
            with self.subTest(raw=raw, reseal=reseal):
                path.write_bytes(raw)
                if reseal:
                    job["details"]["files"][path.name] = w._sha(path)
                with self.assertRaises(HardViolation):
                    w._native_admission(self.c, bank, spec, self.supervisor, self.budget)

    def test_backend_versions_locks_and_distinct_contact_cutoffs_are_pure_nn_contracts(self):
        before = set(sys.modules)
        with patch.object(w.metadata, "version", side_effect=lambda name: "test-"+name):
            contract = w.binding(FakeEnv(6, self.bank, [self.task()]))
            original = w._physical_signature(self.bank)
            job, manifest = self.sealed_checkpoint("versions", contract=contract)
        self.jobs[job["id"]] = job
        versions = contract["environment"]["backend_contract"]
        self.assertEqual(versions["installed_versions"]["mujoco"], "test-mujoco")
        self.assertEqual(versions["requirements_sha256"], {name: w._sha(ROOT/name) for name in w.REQUIREMENTS})
        policy = contract["environment"]["contact_policy"]
        self.assertEqual(policy["native_support_force_tolerance_N"], 1e-6)
        self.assertEqual(policy["native_friction_tolerance_N"], 1e-6)
        self.assertEqual(policy["gpu_loaded_contact_cutoff_N"], 1e-4)
        self.assertFalse(policy["native_gpu_conformance_claimed"])
        with patch.object(w.metadata, "version", return_value="changed"):
            self.assertEqual(w._physical_signature(self.bank), original)
            with self.assertRaisesRegex(ValueError, "636 checkpoint"):
                w._checkpoint(self.c | dict(checkpoint_job=job["id"], checkpoint="checkpoint"), self.supervisor)
        with patch.object(w.metadata, "version", side_effect=AssertionError("No runtime-dependent cross-backend proof")):
            self.assertEqual(w._physical_signature(self.bank), original)
        with patch.object(w.metadata, "version", side_effect=w.metadata.PackageNotFoundError):
            self.assertTrue(all(value is None for value in w._backend_contract()["installed_versions"].values()))
        self.assertFalse(any(name.split(".")[0] in ("mujoco", "jax", "warp", "torch", "boulder_v1")
            for name in set(sys.modules)-before))
        self.assertEqual(manifest["contracts"], contract)

    def test_old_failed_native_protocol_does_not_block_new_qualified_sources(self):
        tasks = [self.task("transfer", 2)]
        bank, spec, _ = self.qualify_bank("foot-bank", self.layout_bank("asymmetric"), tasks)
        failed = (bank["starts"][1]["id"], spec["task_ids"][0])
        old = self.native_witnesses("foot-bank", bank, tasks, failed=failed)
        for job in old:
            self.rewrite_artifact(job["id"], "qualification.json", lambda report: report.__setitem__("physical_signature_sha256", "0"*64))
            job["sources"]["src/boulder_v1/contact_task_control.py"] = "0"*64
        # Even a same-source receipt with a stale/missing epoch is historical.
        old[-1]["sources"] = w._physical_sources() | {
            "configs/macro2_contact_task_layouts_v1.json": w._sha(self.api.layout.CONTRACT)}
        self.rewrite_artifact(old[-1]["id"], "qualification.json", lambda report: report.pop("physical_signature_sha256"))
        original = {job["id"]: (w._sha(Path(job["output"])/"qualification.json"), deepcopy(job["sources"])) for job in old}
        current = self.native_witnesses("foot-bank", bank, tasks)
        archived_ids = {job["id"] for job in old[:-1]}
        def integrity(job):
            if job["id"] in archived_ids:
                raise AssertionError("Historical source inventory must not reach current-source integrity checks")
        self.supervisor.integrity.side_effect = integrity
        c = self.c | dict(operation="train", mode="gpu_train", updates=1, layout_id="asymmetric",
            bank_job="foot-bank", task_list=tasks)
        proof = w._native_admission(c, bank, spec, self.supervisor, self.budget)
        self.assertEqual({row["job"] for row in proof}, {job["id"] for job in current})
        self.assertTrue(all(row["qualified"] for row in proof))
        for row in proof:
            self.assertEqual(row["native_source_proof"]["physical_signature_sha256"], spec["physical_signature_sha256"])
            self.assertEqual(row["native_source_proof"]["sources"], w._physical_sources())
        for job in old:
            self.assertEqual(original[job["id"]], (w._sha(Path(job["output"])/"qualification.json"), job["sources"]))
        self.rewrite_artifact(current[0]["id"], "qualification.json", lambda report: report.__setitem__("model_sha256", "0"*64))
        with self.assertRaisesRegex(ValueError, "receipt mismatch"):
            w._native_admission(c, bank, spec, self.supervisor, self.budget)

    def test_old_passed_native_protocol_and_forged_current_sha_cannot_admit_training(self):
        tasks = [self.task("transfer", 2)]
        bank, spec, _ = self.qualify_bank("foot-bank", self.layout_bank("asymmetric"), tasks)
        old = self.native_witnesses("foot-bank", bank, tasks)
        for job in old:
            self.rewrite_artifact(job["id"], "qualification.json", lambda report: report.__setitem__("physical_signature_sha256", "0"*64))
            job["sources"]["scripts/contact_task_native.py"] = "0"*64
        c = self.c | dict(operation="train", mode="gpu_train", updates=1, layout_id="asymmetric",
            bank_job="foot-bank", task_list=tasks)
        with self.assertRaisesRegex(ValueError, "missing or failed"):
            w._native_admission(c, bank, spec, self.supervisor, self.budget)
        for job in old:
            self.rewrite_artifact(job["id"], "qualification.json", lambda report:
                report.__setitem__("physical_signature_sha256", spec["physical_signature_sha256"]))
        with self.assertRaisesRegex(ValueError, "missing or failed"):
            w._native_admission(c, bank, spec, self.supervisor, self.budget)
        for job in old:
            job["sources"]["scripts/contact_task_native.py"] = w._physical_sources()["scripts/contact_task_native.py"]
            job["sources"].pop("src/boulder_v1/contact_task_control.py")
        with self.assertRaisesRegex(ValueError, "missing or failed"):
            w._native_admission(c, bank, spec, self.supervisor, self.budget)

    def test_layout_family_requires_exact_frozen_seen_and_untrained_validation_categories(self):
        c, checkpoint, banks, _ = self.competence_fixture(second_seen=False, failures=1)
        proof = w._competence_gate(c, self.supervisor, checkpoint, self.budget)
        self.assertEqual(len(proof["seen_geometry_ids"]), 1)
        for evidence in proof["evidence"].values():
            for category in evidence["categories"]:
                self.assertEqual(category["episodes"], 6)
                self.assertEqual(category["successes"], 5)
        with patch.object(w, "_headroom", return_value=False), patch.object(w, "_device", side_effect=AssertionError("No execution")):
            self.assertEqual(w._gpu(c, self.budget, self.root, self.supervisor)["status"], "COOPERATIVE_STOP")
        for request, message in ((c | dict(checkpoint_job=None, checkpoint=None), "checkpoint"),
                (c | dict(trace_job=None), "trace_job"), (c | dict(trace_job="seen-anchor"), "validation_support"),
                (c | dict(seed=8), "seed")):
            with self.subTest(request=request), self.assertRaisesRegex(ValueError, message):
                w._competence_gate(request, self.supervisor, checkpoint if request["checkpoint_job"] else None, self.budget)
        exposed = deepcopy(checkpoint[1])
        exposed["curriculum"]["trained_geometry_ids"].append(banks["validation_support"]["layout"]["geometry_id"])
        with self.assertRaisesRegex(ValueError, "untrained|bindings"):
            w._competence_gate(c, self.supervisor, (checkpoint[0], exposed), self.budget)

    def test_competence_denominators_include_failed_rows_and_cannot_filter_them(self):
        c, checkpoint, _, _ = self.competence_fixture(second_seen=False, failures=2)
        with self.assertRaisesRegex(ValueError, "failures remain"):
            w._competence_gate(c, self.supervisor, checkpoint, self.budget)
        self.rewrite_artifact("unseen-validation", "evaluation.json", lambda report:
            report["catalog_trials"]["ppo"]["metrics"].pop(0))
        with self.assertRaisesRegex(ValueError, "retain every world"):
            w._competence_gate(c, self.supervisor, checkpoint, self.budget)

    def test_competence_rejects_adaptation_wrong_checkpoint_and_nonterminal_trace(self):
        c, checkpoint, _, _ = self.competence_fixture(second_seen=False)
        path = Path(self.jobs["unseen-validation"]["output"])/"evaluation.json"
        original = w._read(path)
        for mutate in (lambda r: r.__setitem__("stats_adaptation", True),
                lambda r: r.__setitem__("optimizer_updates", 1),
                lambda r: r["frozen_checkpoint"].__setitem__("sha256", "0"*64),
                lambda r: r["catalog_trials"]["ppo"]["metrics"][0].__setitem__("seed", 8)):
            path.unlink()
            w._write(path, original)
            self.jobs["unseen-validation"]["details"]["files"]["evaluation.json"] = w._sha(path)
            self.rewrite_artifact("unseen-validation", "evaluation.json", mutate)
            with self.assertRaises(ValueError):
                w._competence_gate(c, self.supervisor, checkpoint, self.budget)
        path.unlink()
        w._write(path, original)
        self.jobs["unseen-validation"]["details"]["files"]["evaluation.json"] = w._sha(path)
        trace = path.parent/"traces.npz"
        with np.load(trace, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        arrays["batch_0_ppo_done"][-1, 0] = False
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **arrays)
        trace.write_bytes(buffer.getvalue())
        self.jobs["unseen-validation"]["details"]["files"]["traces.npz"] = w._sha(trace)
        with self.assertRaisesRegex(ValueError, "terminal worlds"):
            w._competence_gate(c, self.supervisor, checkpoint, self.budget)

    def test_unsupported_perturbation_and_randomization_fail_before_authority_or_device(self):
        from scripts import contact_task_campaign as campaign
        for config, error in ((self.c | dict(perturb=True), ValueError),
                (self.c | dict(phase="qualified_randomization"), NotImplementedError)):
            with self.subTest(config=config), patch.object(campaign, "Supervisor", side_effect=AssertionError("No authority/account inspection")):
                with self.assertRaises(error):
                    runner.run(config)
            with patch.object(w, "load_bank", side_effect=AssertionError("Guard before source/backend work")):
                with self.assertRaises(error):
                    w._gpu(config, self.budget, self.root, self.supervisor)

    def test_scoped_selection_is_write_once_and_test_uses_exact_frozen_actor(self):
        c, checkpoint, banks, _ = self.competence_fixture()
        select_config = c | dict(operation="select", mode="pose_opt", phase="validation", updates=0)
        output = self.root/"selection"
        output.mkdir()
        self.budget.job.update(id="selection", config=select_config, output=str(output))
        with patch.object(w, "_device", side_effect=AssertionError("Selection is pure proof, not physics")):
            result = w.select(select_config, self.budget, output, self.supervisor)
        self.assertEqual(result["status"], "SCOPED_POLICY_SELECTED")
        self.assertFalse(result["policy_selected"]["stage2_complete"])
        self.assertFalse(result["policy_selected"]["stage3_qualified"])
        self.jobs["selection"] = sealed_receipts(dict(id="selection", state="succeeded", config=select_config, output=str(output),
            details=dict(files={"selection.json": w._sha(output/"selection.json")})))
        selected = w._selected(self.supervisor)
        self.assertEqual(selected["frozen_checkpoint"]["sha256"], checkpoint[1]["state_sha256"])
        with self.assertRaisesRegex(ValueError, "write-once"):
            w.select(select_config, self.budget, output, self.supervisor)
        _, spec = w._spec(c, banks["hand_lateral"])
        with self.assertRaisesRegex(ValueError, "Training ended"):
            w._policy_guard(c, banks["hand_lateral"], spec, checkpoint, self.supervisor)
        foot = self.layout_bank("asymmetric")
        foot_config = c | dict(phase="anchor", task_list=[self.task("transfer", 2)], layout_id="asymmetric")
        _, foot_spec = w._spec(foot_config, foot)
        self.assertIsNotNone(w._policy_guard(foot_config, foot, foot_spec, checkpoint, self.supervisor))
        test_bank = self.layout_bank("test_support")
        test_config = c | dict(operation="evaluate", mode="gpu_eval", phase="test", layout_id="test_support")
        _, test_spec = w._spec(test_config, test_bank)
        self.assertIsNotNone(w._policy_guard(test_config, test_bank, test_spec, checkpoint, self.supervisor))
        with self.assertRaisesRegex(ValueError, "exact selected"):
            w._policy_guard(test_config | dict(checkpoint_job="different-actor"), test_bank, test_spec, checkpoint, self.supervisor)
        _, outside = w._spec(test_config | dict(task_list=[self.task("transfer", 0)]), test_bank)
        with self.assertRaisesRegex(ValueError, "categories"):
            w._policy_guard(test_config, test_bank, outside, checkpoint, self.supervisor)
        marker = self.root/"POLICY_SELECTED.json"
        marker.chmod(0o644)
        marker.write_bytes(b"{}")
        with self.assertRaises((ValueError, KeyError)):
            w._selected(self.supervisor)

    def test_selection_needs_two_qualified_trained_geometries_and_test_is_closed_before_it(self):
        c, checkpoint, _, _ = self.competence_fixture(second_seen=False)
        with patch.object(w, "_device", side_effect=AssertionError("No device for incomplete selection proof")):
            with self.assertRaisesRegex(ValueError, "2 seen"):
                w.select(c | dict(operation="select", mode="pose_opt"), self.budget, self.root, self.supervisor)
        test_bank = self.layout_bank("test_support")
        _, spec = w._spec(c, test_bank)
        with self.assertRaisesRegex(ValueError, "POLICY_SELECTED"):
            w._policy_guard(c | dict(operation="evaluate", phase="test"), test_bank, spec, checkpoint, self.supervisor)
        train = c | dict(layout_id="validation_support")
        with self.assertRaisesRegex(ValueError, "never train"):
            w._preflight(train, self.layout_bank("validation_support"), self.budget)

    def test_validation_categories_do_not_cross_contaminate_operation_or_limb(self):
        c, checkpoint, _, _ = self.competence_fixture(second_seen=False)
        for task in (self.task("transfer", 0), self.task("unload", 2)):
            with self.subTest(task=task["id"]), self.assertRaisesRegex(ValueError, "per requested operation/limb"):
                w._competence_gate(c | dict(task_list=[task]), self.supervisor, checkpoint, self.budget)

    def test_source_seal_and_old_producer_rejection(self):
        job, supervisor = self.producer()
        c = self.c | dict(bank_job=job["id"])
        self.assertEqual(w.load_bank(c, supervisor), self.bank)
        with self.assertRaises(ValueError):
            w.load_bank(c, supervisor, validated=True)
        job["config"]["operation"] = "import"
        with self.assertRaisesRegex(HardViolation, "fingerprint"):
            w.load_bank(c, supervisor)
        job["config"]["operation"] = "author"
        job["details"]["files"]["bank.json"] = "0"*64
        with self.assertRaises(HardViolation):
            w.load_bank(c, supervisor)

    def test_all_four_limbs_masks_actual_targets_and_rest_without_placeholder(self):
        tasks = [self.task("transfer", i) for i in range(4)] + [self.task()]
        arrays = self.api.task.task_arrays(tasks, self.bank["fixture_metadata"]["scene"], self.api.layout.HOLD_ORDER)
        np.testing.assert_array_equal(arrays["moving_codes"], [0, 1, 2, 3, -1])
        for i in range(4):
            self.assertEqual(int(arrays["required_mask"][i].sum()), 3)
            self.assertFalse(arrays["required_mask"][i, i])
            self.assertNotIn(tasks[i]["target_hold"], tasks[i]["source_contacts"].values())
        np.testing.assert_array_equal(arrays["target_positions"][-1], [0., 0., 0.])
        self.assertIsNone(tasks[-1]["target_hold"])
        with self.assertRaises(ValueError):
            w._spec(self.c | dict(task_list=[tasks[0] | dict(target_hold="left_hand")]), self.bank)

    def test_preflight_full_cartesian_coverage_and_frozen_quota(self):
        tasks = [self.task("transfer", i) for i in range(4)]
        _, spec, batches = w._preflight(self.c | dict(task_list=tasks+[tasks[0]]*2), self.bank, self.budget)
        self.assertEqual(len(spec["task_ids"]), 4)
        self.assertEqual(len(batches), 4)
        covered = {(self.bank["starts"][world//2 % 3]["id"], batch[0]["moving_limb"])
            for batch in batches for world in range(6)}
        self.assertEqual(len(covered), 12)
        with self.assertRaisesRegex(ValueError, "three requested"):
            w._preflight(self.c, self.bank | dict(starts=self.bank["starts"][:2]), self.budget)
        for c in (self.c | dict(nworld=4), self.c | dict(decisions=599),
                self.c | dict(controller="motor_rates"),
                self.c | dict(operation="evaluate", task_list=tasks+[tasks[0]]*2),
                self.c | dict(task_list=tasks+[self.task(), self.task()])):
            with self.assertRaises((ValueError, NotImplementedError)):
                w._preflight(c, self.bank, self.budget)
        self.budget.job["quota"]["policy_decisions"] = 1
        with self.assertRaises(ValueError):
            w._preflight(self.c, self.bank, self.budget)

    def test_shared_positive_feedback_not_universal_release_or_teacher(self):
        for op in ("rest", "prepare", "unload", "release", "transfer", "recovery"):
            for moving in range(4):
                task = self.task(op, moving)
                arrays = self.api.task.task_arrays([task], self.bank["fixture_metadata"]["scene"], self.api.layout.HOLD_ORDER)
                feedback = self.feedback()
                action = self.api.control.positive_action(arrays, feedback)
                self.assertEqual(action.shape, (1, 26))
                self.assertTrue(np.isfinite(action).all())
                np.testing.assert_array_equal(action[:, 9:], 0.)
                if op not in ("release", "transfer"):
                    self.assertEqual(float(action[0, 8]), 0.)
                    self.assertEqual(float(action[0, 4]), 0.)
                if op in ("release", "transfer") and moving < 2:
                    self.assertEqual(float(action[0, 8]), 0.)
                    feedback["selected_load_N"][:] = 10.
                    self.assertEqual(float(self.api.control.positive_action(arrays, feedback)[0, 8]), 0.)
                    feedback["commands"][:, 5] = .005
                    self.assertEqual(float(self.api.control.positive_action(arrays, feedback)[0, 8]), -1.)
                    feedback["source_window_s"][:] = .49
                    self.assertEqual(float(self.api.control.positive_action(arrays, feedback)[0, 8]), 0.)
                if op == "transfer":
                    feedback["released"][:] = True
                    feedback["selected_attached"][:] = False
                    feedback["commands"][:, 5] = .02
                    self.assertGreater(float(self.api.control.positive_action(arrays, feedback)[0, 4]), 0.)
                    feedback["released"][:] = False
                    self.assertEqual(float(self.api.control.positive_action(arrays, feedback)[0, 4]), 0.)
                    feedback["released"][:] = True
                    feedback["commands"][:, 4:6] = [.98, 0.]
                    self.assertGreater(float(self.api.control.positive_action(arrays, feedback)[0, 4]), 0.)
        self.assertEqual(w._ppo_profile(9)["entropy_coefficient"], .005)
        self.assertEqual(w._ppo_profile(9)["mode"], "scratch")

    def test_positive_hand_preloads_attached_reference_before_requesting_detachment(self):
        for operation in ("release", "transfer"):
            for moving in (0, 1):
                with self.subTest(operation=operation, moving=moving):
                    arrays = self.api.task.task_arrays([self.task(operation, moving)],
                        self.bank["fixture_metadata"]["scene"], self.api.layout.HOLD_ORDER)
                    feedback = self.feedback()
                    feedback["selected_load_N"][:] = 10.
                    before = deepcopy(feedback)
                    action = self.api.control.positive_action(arrays, feedback)
                    self.assertEqual(action[0, 8], 0.)
                    self.assertGreater(action[0, 5], 0.)
                    self.assertLessEqual(action[0, 5], 1.)
                    self.assertEqual(action[0, 4], 0.)
                    for key in feedback:
                        np.testing.assert_array_equal(feedback[key], before[key])
                    feedback["commands"][:, 5] = .004999
                    self.assertEqual(self.api.control.positive_action(arrays, feedback)[0, 8], 0.)
                    feedback["commands"][:, 5] = .005
                    action = self.api.control.positive_action(arrays, feedback)
                    self.assertLess(action[0, 8], -.5)
                    self.assertGreater(action[0, 5], 0.)
                    self.assertEqual(action[0, 4], 0.)
                    self.assertTrue(np.isfinite(action).all())
                    np.testing.assert_array_equal(action[:, 9:], 0.)
                    feedback["selected_reference_error"] = np.array([.001])
                    np.testing.assert_array_equal(self.api.control.positive_action(arrays, feedback), action)
                    feedback["commands"][:, 5] = .015
                    action = self.api.control.positive_action(arrays, feedback)
                    self.assertEqual(action[0, 5], 0.)
                    self.assertEqual(action[0, 4], 0.)
                    self.assertFalse(feedback["released"][0])
                    self.assertTrue(feedback["selected_attached"][0])

    def test_positive_hand_preload_and_detachment_hold_when_measured_safety_gate_fails(self):
        for operation in ("release", "transfer"):
            arrays = self.api.task.task_arrays([self.task(operation, 0)],
                self.bank["fixture_metadata"]["scene"], self.api.layout.HOLD_ORDER)
            feedback = self.feedback()
            feedback["selected_load_N"][:] = 10.
            feedback["commands"][:, 5] = .006
            blocked = (
                dict(selected_load_N=np.array([30.]), selected_load_ratio=np.array([.3])),
                dict(required_support_valid=np.array([False])),
                dict(reference_rate_max=np.array([.030001])),
                dict(target_reference_feasible=np.array([False])),
                dict(source_window_s=np.array([.499])),
                dict(stable=np.array([False])))
            for change in blocked:
                with self.subTest(operation=operation, gate=next(iter(change))):
                    measured = deepcopy(feedback) | change
                    action = self.api.control.positive_action(arrays, measured)
                    self.assertEqual(action[0, 5], 0.)
                    self.assertEqual(action[0, 8], 0.)
                    self.assertEqual(action[0, 4], 0.)
                    self.assertEqual(measured["commands"][0, 5], .006)
            feedback.pop("target_reference_feasible")
            action = self.api.control.positive_action(arrays, feedback)
            self.assertEqual(action[0, 5], 0.)
            self.assertEqual(action[0, 8], 0.)
            feedback["target_reference_feasible"] = np.array([True])
            feedback["selected_load_N"][:] = 30.
            feedback["selected_load_ratio"][:] = .2
            self.assertLess(self.api.control.positive_action(arrays, feedback)[0, 8], -.5)

    def test_positive_rest_and_hand_unload_never_peel_or_request_grip_release(self):
        for operation in ("rest", "prepare", "unload", "recovery"):
            arrays = self.api.task.task_arrays([self.task(operation, 0)],
                self.bank["fixture_metadata"]["scene"], self.api.layout.HOLD_ORDER)
            feedback = self.feedback()
            feedback["selected_load_N"][:] = 10.
            feedback["selected_load_ratio"][:] = .1
            feedback["commands"][:, 5] = .006
            action = self.api.control.positive_action(arrays, feedback)
            self.assertTrue(np.isfinite(action).all())
            np.testing.assert_array_equal(action[0, [4, 5, 8]], 0.)

    def test_twelve_second_trace_clocks_and_terminal_freeze(self):
        b = backend()
        env = FakeEnv(6, self.bank, [self.task()])
        env.early_world = True
        initial = w._initial(b, env, 7)
        rows, trace, status = w.evaluate(b, env, initial, lambda s: np.zeros((6, 26)), self.budget)
        self.assertEqual(status["actual_inner_steps"], 600)
        self.assertEqual(trace["time_s"].shape, (601,))
        self.assertEqual(trace["time_s"][-1], 12.)
        self.assertEqual(rows[0]["actual_duration_s"], .8)
        self.assertEqual(rows[1]["actual_duration_s"], 12.)
        self.assertEqual(self.budget.actual["policy_decisions"], 600*6)
        for name in (*w.FIELDS, *w.GEOMETRY):
            np.testing.assert_array_equal(trace[name][40:, 0], np.broadcast_to(trace[name][40, 0], trace[name][40:, 0].shape))

    def test_all_worlds_early_success_or_failure_charge_only_executed_batches(self):
        for failure in (0, 13):
            with self.subTest(failure=failure):
                env = FakeEnv(6, self.bank, [self.task("transfer", 0)])
                env.terminal_ticks, env.terminal_failure = 400, failure
                initial = w._initial(backend(), env, 7)
                self.budget.actual["policy_decisions"] = 0
                self.budget.job["quota"]["policy_decisions"] = 40*6
                policy = Mock(return_value=np.broadcast_to(np.r_[np.full(9, .1), np.zeros(17)], (6, 26)))
                rows, trace, status = w.evaluate(backend(), env, initial, policy, self.budget)
                self.assertEqual(env.step_calls, 40)
                self.assertEqual(policy.call_count, 4)
                self.assertEqual(status["actual_inner_steps"], 40)
                self.assertEqual(status["policy_decisions"], 40*6)
                self.assertEqual(self.budget.actual["policy_decisions"], 40*6)
                self.assertFalse(status["horizon_executed"])
                self.assertFalse(status["cooperative_headroom_stop"])
                self.assertEqual(status["status"], "PHYSICAL_TERMINAL_FAILURE" if failure else "PHYSICAL_TERMINAL_SUCCESS")
                self.assertEqual(trace["time_s"].shape, (41,))
                self.assertEqual(trace["time_s"][-1], .8)
                self.assertEqual(len(rows), 6)
                self.assertTrue(all(row["done"] and row["actual_duration_s"] == .8 and not row["completed_horizon"] for row in rows))
                self.assertTrue(all(row["task_success"] is (failure == 0) for row in rows))

    def test_staggered_terminal_worlds_run_until_last_live_world_without_padding(self):
        env = FakeEnv(6, self.bank, [self.task()])
        env.terminal_ticks = np.arange(1, 7)*100
        initial = w._initial(backend(), env, 7)
        rows, trace, status = w.evaluate(backend(), env, initial, lambda state: np.zeros((6, 26)), self.budget)
        self.assertEqual(env.step_calls, 60)
        self.assertEqual(status["actual_inner_steps"], 60)
        self.assertEqual(self.budget.actual["policy_decisions"], 60*6)
        self.assertEqual(len(trace["time_s"]), 61)
        self.assertAlmostEqual(trace["time_s"][-1], 1.2)
        for world, row in enumerate(rows):
            self.assertAlmostEqual(row["actual_duration_s"], (world+1)*.2)
            terminal = (world+1)*10
            for name in (*w.FIELDS, *w.GEOMETRY):
                np.testing.assert_array_equal(trace[name][terminal:, world],
                    np.broadcast_to(trace[name][terminal, world], trace[name][terminal:, world].shape))

    def test_initially_terminal_batch_has_no_actor_or_step_calls_or_quota_charge(self):
        env = FakeEnv(6, self.bank, [self.task()])
        env.prep_valid[:] = False
        initial = w._initial(backend(), env, 7)
        policy = Mock(side_effect=AssertionError("No actor call without live worlds"))
        self.budget.job["quota"]["policy_decisions"] = 0
        rows, trace, status = w.evaluate(backend(), env, initial, policy, self.budget)
        self.assertEqual(env.step_calls, 0)
        self.assertEqual(self.budget.actual["policy_decisions"], 0)
        self.assertEqual(status["actual_inner_steps"], 0)
        self.assertEqual(status["status"], "PHYSICAL_TERMINAL_FAILURE")
        np.testing.assert_array_equal(trace["time_s"], [0.])
        self.assertEqual(len(rows), 6)
        policy.assert_not_called()
        self.budget.check.side_effect = RuntimeError("STOP")
        with self.assertRaisesRegex(RuntimeError, "STOP"):
            w.evaluate(backend(), env, initial, policy, self.budget)

    def test_terminal_source_failures_are_preserved_even_if_unused_actor_outputs_nan(self):
        env = FakeEnv(6, self.bank, [self.task()])
        env.prep_valid[0] = False
        initial = w._initial(backend(), env, 7)
        def policy(state):
            action = np.zeros((6, 26))
            action[:2] = np.nan
            return action
        rows, trace, _ = w.evaluate(backend(), env, initial, policy, self.budget)
        self.assertEqual(len(rows), 6)
        self.assertEqual([row["failure"] for row in rows[:2]], [13, 13])
        self.assertTrue(all(not row["physical_valid"] and not row["task_success"] for row in rows[:2]))
        np.testing.assert_array_equal(trace["qpos"][:, :2], np.broadcast_to(trace["qpos"][0, :2], trace["qpos"][:, :2].shape))

    def test_failed_preparation_rows_preserved_and_no_false_skill_qualification(self):
        b = backend()
        env = FakeEnv(6, self.bank, [self.task()])
        _, spec = w._spec(self.c, self.bank)
        with patch.object(w, "_positive", return_value=lambda s: np.ones((6, 26))*np.r_[np.ones(9), np.zeros(17)]):
            trials, _ = w._trials(b, env, self.c, spec, self.budget, {})
        report = w._qualification(spec, self.bank, trials)
        self.assertTrue(report["training_gate"])
        self.assertTrue(all(row["maintenance_only"] for row in report["source_evidence"]))
        trials["positive"]["metrics"][0]["source_preparation_valid"] = False
        self.assertFalse(w._qualification(spec, self.bank, trials)["training_gate"])
        self.assertEqual(len(trials["positive"]["metrics"]), 6)
        env.prep_valid[0] = False
        initial = w._initial(b, env, 7)
        np.testing.assert_array_equal(initial.done, [True, True, False, False, False, False])
        for row in trials["positive"]["metrics"]:
            row["source_preparation_valid"] = True
        task = self.task("unload", 2)
        _, spec = w._spec(self.c | dict(task_list=[task]), self.bank)
        for trial in trials.values():
            for row in trial["metrics"]:
                row.update(task=task, task_id=self.api.task.bind_task(task, self.bank["fixture_metadata"]["scene"])["task_id"])
        self.assertFalse(w._qualification(spec, self.bank, trials)["training_gate"])

    def test_binding_family_excludes_actual_xml_and_checkpoint_rejects_old_abis(self):
        contract = w.binding(FakeEnv(6, self.bank, [self.task()]))
        self.assertEqual(contract["observation"]["size"], 636)
        self.assertEqual(contract["action"]["active_actions"], 9)
        self.assertNotIn("model_xml_sha256", json.dumps(contract))
        job, supervisor = self.producer("gpu_train", "train", {"unused.json": {}})
        path = Path(job["output"])/"checkpoint"
        manifest = numeric_checkpoint(path, contract)
        for name in ("state.npz", "manifest.json"):
            job["details"]["files"]["checkpoint/"+name] = w._sha(path/name)
        c = self.c | dict(checkpoint_job=job["id"], checkpoint="checkpoint")
        self.assertIsNotNone(w._checkpoint(c, supervisor, contract))
        for size in (459, 628, 718):
            manifest["contracts"]["observation"]["size"] = size
            (path/"manifest.json").unlink()
            w._write(path/"manifest.json", manifest)
            job["details"]["files"]["checkpoint/manifest.json"] = w._sha(path/"manifest.json")
            with self.assertRaises(ValueError):
                w._checkpoint(c, supervisor)

    def test_proof_stop_headroom_and_legacy_tasks_fail_before_device(self):
        output = self.root/"current"
        output.mkdir()
        self.budget.job["output"] = str(output)
        supervisor = self.supervisor
        with patch.object(w, "_device", side_effect=AssertionError("No device")), patch.object(w, "load_bank", return_value=self.bank):
            self.budget.check.side_effect = RuntimeError("STOP")
            with self.assertRaisesRegex(RuntimeError, "STOP"):
                w.run(self.c, self.budget, output, supervisor)
            self.budget.check.side_effect = None
            with self.assertRaises(ValueError):
                w.run(self.c, self.budget, self.root, supervisor)
            self.budget.job["config"] = self.c = self.c | dict(operation="legacy_probe")
            with self.assertRaisesRegex(ValueError, "absent contact tasks"):
                w.run(self.c, self.budget, output, supervisor)

    def test_shared_dispatch_requires_explicit_matching_authority_and_worker(self):
        output = self.root/"current"
        output.mkdir()
        self.budget.job["output"] = str(output)
        with patch.object(w, "_gpu", return_value=dict(status="fake")) as gpu:
            for identity, module in w.AUTHORITIES.items():
                if identity == "macro2-research-mode-v3":
                    continue  # Strict V3 proof is covered by test_track_a_science.
                with self.subTest(identity=identity):
                    self.supervisor.authorization_id, self.supervisor.worker_module = identity, module
                    self.assertEqual(w.run(self.c, self.budget, output, self.supervisor), dict(status="fake"))
                    self.assertIs(gpu.call_args.args[-1], self.supervisor)
            for identity, module in ((None, None), ("unknown", "scripts.contact_task_worker"),
                    ("macro2-task-driven-support-v1", autonomous.WORKER_MODULE),
                    (autonomous.AUTH_ID, "scripts.contact_task_worker"), ([], autonomous.WORKER_MODULE)):
                with self.subTest(identity=identity, module=module):
                    self.supervisor.authorization_id, self.supervisor.worker_module = identity, module
                    with self.assertRaisesRegex(ValueError, "Historical supervisors"):
                        w.run(self.c, self.budget, output, self.supervisor)
            self.assertEqual(gpu.call_count, len(w.AUTHORITIES)-1)
        from scripts import contact_task_campaign as campaign
        authorization = self.root/"new-authority.json"
        w._write(authorization, dict(authorization_id=autonomous.AUTH_ID, worker_module=autonomous.WORKER_MODULE,
            quota_contract=self.c["quota_contract"], quota_version=1))
        with patch.object(campaign.long.Supervisor, "__init__", side_effect=AssertionError("No old account inspection")) as init:
            with self.assertRaisesRegex(ValueError, "exact contact-task identity"):
                campaign.Supervisor(self.root/"old-runs", authorization)
            init.assert_not_called()
        self.assertFalse((self.root/"old-runs").exists())
        old = object.__new__(campaign.Supervisor)
        old.directory = self.root
        with patch.object(old, "integrity", side_effect=HardViolation("STOP: old authority closed")), \
                patch.object(w, "_gpu", side_effect=AssertionError("No old account/backend execution")):
            with self.assertRaisesRegex(HardViolation, "STOP"):
                w.run(self.c, self.budget, output, old)

    def test_autonomous_facade_binds_current_job_auth_config_and_never_spoofs_identity(self):
        output = self.root/"current"
        output.mkdir()
        self.budget.job.update(output=str(output), authorization_sha256="a"*64)
        owner = S(directory=self.root, authorization_id=autonomous.AUTH_ID, worker_module=autonomous.WORKER_MODULE,
            rules=dict(authorization_id=autonomous.AUTH_ID, worker_module=autonomous.WORKER_MODULE,
                quota_contract=self.c["quota_contract"], quota_version=1), _authorization_sha256="a"*64,
            get=Mock(side_effect=lambda identity: deepcopy(self.budget.job)),
            validate_config=Mock(side_effect=lambda config: deepcopy(config)), integrity=Mock())
        with patch.object(w, "_gpu", return_value=dict(status="fake")) as gpu:
            result = autonomous.run(self.c, self.budget, output, owner)
            self.assertEqual(result, dict(status="fake"))
            gpu.assert_called_once_with(self.c, self.budget, output, owner)
            self.assertEqual(owner.authorization_id, autonomous.AUTH_ID)
            self.assertEqual(owner.worker_module, autonomous.WORKER_MODULE)
            owner.integrity.assert_called_once_with(self.budget.job)
        for key, value in (("authorization_id", "macro2-task-driven-support-v1"),
                ("worker_module", "scripts.contact_task_worker"), ("_authorization_sha256", "0"*64)):
            original = getattr(owner, key)
            with self.subTest(key=key), patch.object(owner, key, value), \
                    patch.object(w, "run", side_effect=AssertionError("No shared execution for invalid facade")):
                with self.assertRaises(ValueError):
                    autonomous.run(self.c, self.budget, output, owner)
            self.assertEqual(getattr(owner, key), original)
        for rules in (owner.rules | dict(authorization_id="old"), owner.rules | dict(worker_module="arbitrary.path"),
                owner.rules | dict(quota_version=True)):
            with self.subTest(rules=rules), patch.object(owner, "rules", rules), self.assertRaises(ValueError):
                autonomous.run(self.c, self.budget, output, owner)
        with patch.object(owner, "validate_config", return_value=self.c | dict(seed=99)), self.assertRaises(ValueError):
            autonomous.run(self.c, self.budget, output, owner)
        with patch.object(owner, "get", return_value=self.budget.job | dict(authorization_sha256="0"*64)), \
                self.assertRaisesRegex(ValueError, "authenticated reservation"):
            autonomous.run(self.c, self.budget, output, owner)
        with self.assertRaisesRegex(ValueError, "current autonomous"):
            autonomous.run(self.c | dict(seed=99), self.budget, output, owner)
        with self.assertRaisesRegex(ValueError, "canonical output"):
            autonomous.run(self.c, self.budget, self.root, owner)
        owner.integrity.side_effect = HardViolation("live output guard")
        with patch.object(w, "_gpu", side_effect=AssertionError("No route before live guard")), \
                self.assertRaisesRegex(HardViolation, "live output guard"):
            autonomous.run(self.c, self.budget, output, owner)
        self.budget.check.side_effect = HardViolation("STOP")
        owner.get.reset_mock()
        with self.assertRaisesRegex(HardViolation, "STOP"):
            autonomous.run(self.c, self.budget, output, owner)
        owner.get.assert_not_called()

    def test_autonomous_fixed_routes_preserve_unsupported_profiles_and_selection_guards(self):
        output = self.root/"current"
        output.mkdir()
        self.budget.job.update(output=str(output), authorization_sha256="a"*64)
        owner = S(directory=self.root, authorization_id=autonomous.AUTH_ID, worker_module=autonomous.WORKER_MODULE,
            rules=dict(authorization_id=autonomous.AUTH_ID, worker_module=autonomous.WORKER_MODULE,
                quota_contract=self.c["quota_contract"], quota_version=1), _authorization_sha256="a"*64,
            get=lambda identity: self.budget.job, validate_config=lambda config: config, integrity=Mock())
        requests = ((dict(variant=1), ValueError), (dict(action_scale=.5), ValueError),
            (dict(reward_variant="other"), ValueError), (dict(model_variant="legacy"), ValueError),
            (dict(repeats=2), ValueError), (dict(perturb=True), ValueError),
            (dict(phase="qualified_randomization"), NotImplementedError),
            (dict(operation="legacy_probe", task_list=[self.task()]), ValueError))
        with patch.object(w, "_device", side_effect=AssertionError("No device for unsupported requests")), \
                patch.object(w, "_gpu", side_effect=AssertionError("No GPU route for unsupported profiles")):
            for update, error in requests:
                request = self.c | update
                self.budget.job["config"] = request
                with self.subTest(update=update), self.assertRaises(error):
                    autonomous.run(request, self.budget, output, owner)
        for operation, mode, hook in (("select", "pose_opt", "select"), ("export", "pose_opt", "export_prior"),
                ("edge_gpu", "gpu_validate", "edge_gpu")):
            request = self.c | dict(operation=operation, mode=mode)
            self.budget.job["config"] = request
            with self.subTest(operation=operation), patch.object(w, hook, side_effect=ValueError("existing gate")) as gate:
                with self.assertRaisesRegex(ValueError, "existing gate"):
                    autonomous.run(request, self.budget, output, owner)
                gate.assert_called_once_with(request, self.budget, output, owner)
        # The genuine new authority still cannot bypass the fixed legacy sources.
        from scripts import contact_task_legacy as legacy
        request = self.c | dict(operation="legacy_probe", mode="gpu_validate", task_list=None, updates=0)
        self.budget.job["config"] = request
        with patch.object(legacy, "_device", side_effect=AssertionError("No historical backend")):
            with self.assertRaisesRegex(ValueError, "Explicit fixed0fae/checkpoint100 source"):
                autonomous.run(request, self.budget, output, owner)

    def test_closed_loop_export_is_explicit_and_default_prior_route_is_unchanged(self):
        from scripts import contact_task_policy as policy
        output = self.root/"current"
        output.mkdir()
        self.budget.job["output"] = str(output)
        for identity, module in w.AUTHORITIES.items():
            if identity == "macro2-research-mode-v3":
                continue  # This fixture has no V3 authorization/schema proof.
            self.supervisor.authorization_id, self.supervisor.worker_module = identity, module
            for source in (dict(prior_job="prior", prior_checkpoint="checkpoint"),
                    dict(checkpoint_job="actor", checkpoint="checkpoint")):
                for control in ("positive", "closed_loop"):
                    request = self.c | dict(operation="export", mode="pose_opt", native_control=control) | source
                    self.budget.job["config"] = request
                    with self.subTest(identity=identity, source=source, control=control), \
                            patch.object(w, "export_prior", return_value={"route": "prior"}) as prior, \
                            patch.object(policy, "export", return_value={"route": "portable", "actor_calls": 2}) as portable:
                        expected = portable if control == "closed_loop" else prior
                        other = prior if control == "closed_loop" else portable
                        self.assertEqual(w.run(request, self.budget, output, self.supervisor), expected.return_value)
                        expected.assert_called_once_with(request, self.budget, output, self.supervisor)
                        other.assert_not_called()

    def test_fake_gpu_evaluation_matches_exact_video_producer_contract(self):
        from scripts import contact_task_video as video
        task = self.task("unload", 2)
        c = self.c | dict(operation="evaluate", mode="gpu_eval", task_list=[self.task(), task]*3,
            checkpoint_job="train", checkpoint="checkpoint", bank_job="bank")
        bank = deepcopy(self.bank)
        bank["physical_signature_sha256"] = w._physical_signature(bank)
        contract = w.binding(FakeEnv(6, bank, [self.task()]))
        checkpoint = (self.root, dict(contracts=contract, state_sha256="f"*64, curriculum=dict(trained_geometry_ids=[])))
        b = backend()
        b.Env = FakeEnv
        b.g = S(infer=lambda learner, obs, config: np.broadcast_to(np.r_[np.ones(9)*.1, np.zeros(17)], (6, 26)))
        positive = lambda b, env, initial: lambda state: np.broadcast_to(np.r_[np.ones(9)*.1, np.zeros(17)], (6, 26))
        with patch.object(w, "load_bank", return_value=bank), patch.object(w, "_admission", return_value={}), \
                patch.object(w, "_checkpoint", return_value=checkpoint), patch.object(w, "_device", return_value=b), \
                patch.object(w, "_load_learner", return_value=(None, None, {})), patch.object(w, "_positive", side_effect=positive):
            result = w._gpu(c, self.budget, self.root, S(directory=self.root))
        self.assertTrue(result["complete"])
        self.assertEqual(result["schema"], "contact_task_evaluation_v1")
        self.assertEqual(len(result["catalog_trials"]["zero"]["metrics"]), 12)
        self.assertEqual(result["prior_comparison"]["status"], "UNAVAILABLE")
        self.assertNotIn("frozen_prior", result["arms"])
        panels, horizon, observation, model = video._panels(c | dict(candidate=3), c, result, bank,
            self.root/"traces.npz", self.budget)
        self.assertEqual(len(panels), 3)
        self.assertEqual(horizon, 12.)
        self.assertEqual(observation["size"], 636)
        self.assertEqual(model["neq"], 8)
        self.assertEqual(self.budget.actual["policy_decisions"], 6*600*6)

    def test_headroom_partial_trace_and_pre_device_admission(self):
        b = backend()
        env = FakeEnv(6, self.bank, [self.task()])
        initial = w._initial(b, env, 7)
        with patch.object(w, "_headroom", side_effect=[True]*20+[False]):
            _, trace, status = w.evaluate(b, env, initial, lambda state: np.zeros((6, 26)), self.budget)
        self.assertEqual(trace["time_s"][-1], .4)
        self.assertEqual(status["actual_inner_steps"], 20)
        self.assertTrue(status["cooperative_headroom_stop"])
        c = self.c | dict(operation="train", mode="gpu_train", updates=1, bank_job="bank")
        with patch.object(w, "load_bank", return_value=self.bank), \
                patch.object(w, "_admission", side_effect=ValueError("unqualified source/task")), \
                patch.object(w, "_device", side_effect=AssertionError("No device before evidence")):
            with self.assertRaisesRegex(ValueError, "unqualified"):
                w._gpu(c, self.budget, self.root, S())

    def test_single_task_early_transfer_recording_keeps_actual_clocks_for_video(self):
        from scripts import contact_task_video as video
        task = self.task("transfer", 0)
        c = self.c | dict(operation="evaluate", mode="gpu_eval", task_list=[task],
            checkpoint_job="train", checkpoint="checkpoint", bank_job="bank")
        bank = dict(self.bank, physical_signature_sha256=w._physical_signature(self.bank))
        contract = w.binding(FakeEnv(6, bank, [task]))
        checkpoint = (self.root, dict(contracts=contract, state_sha256="f"*64, curriculum=dict(trained_geometry_ids=[])))
        class TransferEnv(FakeEnv):
            def step(self, state, action):
                after = super().step(state, action)
                success = after.metrics["controlled"] & (after.ticks >= 400)
                horizon = after.ticks >= 6000
                return after._replace(done=success | horizon, failure=np.where(horizon & ~success, 14, 0))
        b = backend()
        b.Env = TransferEnv
        action = np.broadcast_to(np.r_[np.full(9, .1), np.zeros(17)], (6, 26))
        b.g = S(infer=lambda learner, obs, config: action)
        with patch.object(w, "load_bank", return_value=bank), patch.object(w, "_admission", return_value={}), \
                patch.object(w, "_checkpoint", return_value=checkpoint), patch.object(w, "_device", return_value=b), \
                patch.object(w, "_load_learner", return_value=(None, None, {})), \
                patch.object(w, "_positive", return_value=lambda state: action):
            report = w._gpu(c, self.budget, self.root, S(directory=self.root))
        self.assertTrue(report["complete"])
        self.assertEqual(self.budget.actual["policy_decisions"], (600+40+40)*6)
        self.assertTrue(report["arms"]["zero"]["status"]["horizon_executed"])
        for arm in ("positive", "ppo"):
            trial = report["arms"][arm]
            self.assertEqual(trial["status"]["status"], "PHYSICAL_TERMINAL_SUCCESS")
            self.assertEqual(trial["status"]["actual_inner_steps"], 40)
            self.assertFalse(trial["status"]["horizon_executed"])
            self.assertTrue(all(row["task_success"] and not row["completed_horizon"] for row in trial["metrics"]))
        panels, horizon, _, _ = video._panels(c | dict(candidate=0), c, report, bank, self.root/"traces.npz", self.budget)
        self.assertEqual(horizon, 12.)
        self.assertEqual([panel["last"] for panel in panels], [600, 40, 40])
        self.assertEqual([len(panel["arrays"]["time_s"]) for panel in panels], [601, 41, 41])

    def test_mixed_catalog_unequal_terminal_lengths_retain_all_rows_and_raw_traces(self):
        from scripts import contact_task_video as video
        tasks = [self.task("transfer", i) for i in (0, 1)]
        c = self.c | dict(operation="evaluate", mode="gpu_eval", task_list=tasks*3,
            checkpoint_job="train", checkpoint="checkpoint", bank_job="bank")
        contract = w.binding(FakeEnv(6, self.bank, [tasks[0]]))
        checkpoint = (self.root, dict(contracts=contract, state_sha256="f"*64, curriculum=dict(trained_geometry_ids=[])))
        class CatalogEnv(FakeEnv):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                # Reproduce the real mixed-catalog 420/589 recorded-step split.
                self.terminal_ticks = 4200 if self.tasks[0]["moving_limb"] == "LEFT_HAND" else 5890
            def step(self, state, action):
                after = super().step(state, action)
                return after._replace(failure=np.where(after.done & ~after.metrics["controlled"], 13, 0))
        b = backend()
        b.Env = CatalogEnv
        action = np.broadcast_to(np.r_[np.full(9, .1), np.zeros(17)], (6, 26))
        b.g = S(infer=lambda learner, obs, config: action)
        bank = dict(self.bank, physical_signature_sha256=w._physical_signature(self.bank))
        with patch.object(w, "load_bank", return_value=bank), patch.object(w, "_admission", return_value={}), \
                patch.object(w, "_checkpoint", return_value=checkpoint), patch.object(w, "_device", return_value=b), \
                patch.object(w, "_load_learner", return_value=(None, None, {})), \
                patch.object(w, "_positive", return_value=lambda state: action):
            report = w._gpu(c, self.budget, self.root, S(directory=self.root))
        self.assertTrue(report["complete"])
        self.assertTrue(report["catalog_complete"])
        self.assertTrue(report["display_complete"])
        self.assertEqual(report["status"], "EVALUATION_FINISHED")
        self.assertEqual(self.budget.actual["policy_decisions"], 3*(420+589)*6)
        for arm in ("zero", "positive", "ppo"):
            self.assertEqual(len(report["catalog_trials"][arm]["metrics"]), 12)
            alignment = report["arms"][arm]["terminal_freeze_alignment"]
            self.assertEqual(alignment["source_batch_recorded_lengths"], [421, 590])
            self.assertEqual(alignment["per_row_actual_recorded_lengths"], [421, 590]*3)
            self.assertEqual(alignment["per_row_end_times_s"], [8.4, 11.78]*3)
            self.assertEqual(alignment["additional_policy_decisions"], 0)
        self.assertEqual(sum(row["failure"] == 13 for row in report["catalog_trials"]["zero"]["metrics"]), 12)
        with np.load(self.root/"traces.npz", allow_pickle=False) as archive:
            for batch, count in ((0, 421), (1, 590)):
                for arm in ("zero", "positive", "ppo"):
                    self.assertEqual(archive[f"batch_{batch}_{arm}_qpos"].shape, (count, 6, 32))
                    self.assertEqual(len(archive[f"batch_{batch}_{arm}_time_s"]), count)
            for arm in ("zero", "positive", "ppo"):
                np.testing.assert_array_equal(archive[arm+"_time_s"], np.arange(590)*w.INNER_DT)
                for name in ("qpos", "qvel", "ctrl", "eq_active", "done", "failure", *w.GEOMETRY, "metric_phase"):
                    display = archive[arm+"_"+name]
                    np.testing.assert_array_equal(display[:421, 0], archive[f"batch_0_{arm}_{name}"][:, 0])
                    np.testing.assert_array_equal(display[420:, 0], np.repeat(display[420:421, 0], 170, axis=0))
        panels, _, _, _ = video._panels(c | dict(candidate=0), c, report, bank, self.root/"traces.npz", self.budget)
        self.assertEqual([panel["last"] for panel in panels], [420, 420, 420])
        original_trials = w._trials
        for mutation in ("cooperative", "missing_arm", "nonterminal_row", "nonterminal_trace", "incomplete_status"):
            def incomplete(*args):
                trials, traces = original_trials(*args)
                if mutation == "cooperative":
                    trials["positive"]["status"]["cooperative_headroom_stop"] = True
                elif mutation == "missing_arm":
                    del trials["ppo"], traces["ppo"]
                elif mutation == "nonterminal_row":
                    trials["positive"]["metrics"][-1]["done"] = False
                elif mutation == "nonterminal_trace":
                    traces["positive"]["done"][-1, -1] = False
                else:
                    trials["positive"]["status"]["complete"] = False
                return trials, traces
            output = self.root/mutation
            output.mkdir()
            with self.subTest(mutation=mutation), patch.object(w, "load_bank", return_value=bank), \
                    patch.object(w, "_admission", return_value={}), patch.object(w, "_checkpoint", return_value=checkpoint), \
                    patch.object(w, "_device", return_value=b), patch.object(w, "_load_learner", return_value=(None, None, {})), \
                    patch.object(w, "_positive", return_value=lambda state: action), patch.object(w, "_trials", side_effect=incomplete):
                partial = w._gpu(c, self.budget, output, S(directory=self.root))
            self.assertFalse(partial["complete"])
            self.assertFalse(partial["display_complete"])
            self.assertNotIn("positive", partial["arms"])
            with np.load(output/"traces.npz", allow_pickle=False) as archive:
                self.assertIn("batch_0_positive_qpos", archive.files)
                self.assertNotIn("positive_qpos", archive.files)

    def test_native_hook_retains_partial_400_interval_capture(self):
        output = self.root/"current"
        output.mkdir()
        c = self.c | dict(operation="native", mode="native_qual")
        self.budget.job.update(config=c, output=str(output))
        module = ModuleType("scripts.contact_task_native")
        def native(config, budget, directory, supervisor):
            report = dict(complete=False, actual_native_intervals=400, capture_interval=400, status="COOPERATIVE_STOP")
            w._write(directory/"native.json", report)
            return report
        module.run = native
        with patch.dict(sys.modules, {module.__name__: module}):
            result = w.run(c, self.budget, output, self.supervisor)
        self.assertEqual(result["actual_native_intervals"], 400)
        self.assertEqual(w._read(output/"native.json"), result)

    def test_monitor_is_bounded_to_fifteen_seconds_and_checks_stop(self):
        output = self.root/"current"
        output.mkdir()
        c = self.c | dict(operation="monitor_probe", mode="pose_opt")
        self.budget.job.update(config=c, output=str(output))
        clock = [100.]
        def sleep(duration):
            clock[0] += duration
        with patch.object(w.time, "monotonic", side_effect=lambda: clock[0]), patch.object(w.time, "sleep", side_effect=sleep):
            result = w.run(c, self.budget, output, self.supervisor)
        self.assertEqual(clock[0], 115.)
        self.assertEqual(result["duration_cap_s"], 15.)
        self.assertGreater(self.budget.check.call_count, 200)

    def test_teacher_free_h64_training_counts_and_checkpoint_cadence(self):
        b = backend()
        env = FakeEnv(6, self.bank, [self.task(), self.task("unload", 0)]*3)
        def reset():
            initial = w._initial(b, env, 7)
            counts = np.zeros((6, 15), np.int32)
            counts[:, 13] = np.arange(1, 7)
            return initial._replace(metrics=dict(initial.metrics, terminal_failure_counts=counts))
        env.reset = reset
        c = self.c | dict(operation="train", updates=17, bank_job="bank")
        contract = w.binding(env)
        _, spec = w._spec(c, self.bank)
        Learner = namedtuple("Learner", "rollouts environment_transitions bc_attempts")
        saved, calls = [], []
        def train(rollout, state, **kwargs):
            calls.append(kwargs)
            self.assertEqual(rollout.action_size, 26)
            self.assertEqual(rollout.decision_dt, .2)
            self.assertEqual(kwargs["horizon"], 64)
            self.assertEqual(kwargs["updates"], 1)
            self.assertNotIn("demonstrations", kwargs)
            self.assertNotIn("baseline", kwargs)
            kwargs["budget"].charge("optimizer_updates", 4)
            learner = kwargs["learner"]
            return state, learner._replace(rollouts=learner.rollouts+1,
                environment_transitions=learner.environment_transitions+6*64), dict(proposals_finite=True, bc=None)
        def save(path, learner, **kwargs):
            saved.append(path.name)
            path.mkdir()
            self.assertTrue(kwargs["curriculum"]["teacher_free"])
            self.assertEqual(kwargs["config"].active_actions, 9)
        b.g = S(PPOConfig=lambda **kwargs: S(**kwargs), init_learner=lambda *args, **kwargs: Learner(0, 0, 0),
            training_kernels=lambda *args: None, train=train, save_checkpoint=save)
        self.budget.job["quota"]["optimizer_updates"] = 68
        result = w._train(b, env, c, spec, {}, None, self.budget, self.root, contract, [], None)
        self.assertEqual(result["RL_transitions"], 17*6*64)
        self.assertEqual(self.budget.actual["policy_decisions"], 17*6*64)
        self.assertEqual(self.budget.actual["optimizer_updates"], 68)
        self.assertEqual(saved, [f"checkpoint-{i:010d}" for i in (4, 8, 12, 16, 17)])
        self.assertFalse(result["teacher_targets"])
        self.assertEqual(result["BC_attempts"], 0)
        self.assertEqual(len(calls), 17)
        histogram = result["terminal_failure_histogram_by_task"]
        self.assertEqual(len(histogram), 2)
        self.assertEqual(histogram[env.task_ids[0]]["failure_counts"]["13"], 1+3+5)
        self.assertEqual(histogram[env.task_ids[1]]["failure_counts"]["13"], 2+4+6)

    def test_training_carrier_retains_one_policy_transition_with_terminal_padding(self):
        b = backend()
        def scan(function, carry, unused, *, length):
            for _ in range(length):
                carry, _ = function(carry, None)
            return carry, None
        b.jax.lax = S(scan=scan)
        Carry = namedtuple("Carry", "done reward elapsed")
        class TrainingEnv:
            nworld, action_size = 2, 9
            calls = physical_calls = 0
            def step(self, state, action):
                self.calls += 1
                if np.all(state.done):
                    return state._replace(reward=np.zeros(2), elapsed=np.zeros(2))
                self.physical_calls += 1
                return Carry(np.full(2, self.physical_calls == 3), np.ones(2), np.full(2, .02))
        env = TrainingEnv()
        carrier = w._TrainingCarrier(b, env)
        state = carrier.step(Carry(np.zeros(2, bool), np.zeros(2), np.zeros(2)), np.zeros((2, 26)))
        self.assertEqual(carrier.decision_dt, .2)
        self.assertEqual(env.calls, 10)
        self.assertEqual(env.physical_calls, 3)
        np.testing.assert_allclose(state.elapsed, .06)
        np.testing.assert_array_equal(state.reward, 3.)
        self.assertEqual(self.budget.actual["policy_decisions"], 0)

    def test_rest_region_acquisition_is_pinned_and_has_no_foot_release(self):
        region = next(task["root_region"] for task in self.api.layout.contract()["tasks"] if task["id"] == "A_rest")
        task = self.task() | dict(root_region=region)
        arrays = self.api.task.task_arrays([task], self.bank["fixture_metadata"]["scene"], self.api.layout.HOLD_ORDER)
        np.testing.assert_allclose(arrays["root_region_sizes"], [[.05, .06, .012]])
        self.assertTrue(arrays["root_region_required"][0])
        feedback = self.feedback()
        feedback["cold_root_position"][0] = np.asarray(region["center_m3"])+[0., 0., .04]
        feedback["root_position"][:] = feedback["cold_root_position"]
        action = self.api.control.positive_action(arrays, feedback)
        self.assertTrue(np.isfinite(action).all())
        self.assertLess(action[0, 2], 0.)
        np.testing.assert_array_equal(action[0, 4:], 0.)
        w._spec(self.c | dict(task_list=[task]), self.bank)
        changed = deepcopy(task)
        changed["root_region"]["center_m3"][2] += .04
        with self.assertRaisesRegex(ValueError, "pinned"):
            w._spec(self.c | dict(task_list=[changed]), self.bank)
        self.assertFalse(self.api.task.task_satisfied(task, active_contacts=task["source_contacts"], force_ratio=0.,
            stable_window_s=.5, root_position=feedback["root_position"][0].tolist()))
        self.assertTrue(self.api.task.task_satisfied(task, active_contacts=task["source_contacts"], force_ratio=0.,
            stable_window_s=.5, root_position=region["center_m3"]))

    def test_missing_nonfinite_or_unproven_feedback_never_opens_grip_or_advances(self):
        task = self.task("transfer", 0)
        arrays = self.api.task.task_arrays([task], self.bank["fixture_metadata"]["scene"], self.api.layout.HOLD_ORDER)
        feedback = self.feedback()
        feedback["selected_load_N"][:] = 10.
        feedback["commands"][:, 5] = .005
        self.assertLess(self.api.control.positive_action(arrays, feedback)[0, 8], -.5)
        feedback["target_reference_feasible"][:] = False
        self.assertEqual(self.api.control.positive_action(arrays, feedback)[0, 8], 0.)
        feedback["released"][:] = True
        feedback["selected_attached"][:] = False
        feedback["commands"][:, 5] = .02
        self.assertEqual(self.api.control.positive_action(arrays, feedback)[0, 4], 0.)
        feedback.pop("target_reference_feasible")
        self.assertEqual(self.api.control.positive_action(arrays, feedback)[0, 4], 0.)
        feedback.pop("selected_load_N")
        np.testing.assert_array_equal(self.api.control.positive_action(arrays, feedback), 0.)
        feedback = self.feedback()
        feedback["root_position"][:] = np.nan
        action = self.api.control.positive_action(arrays, feedback)
        self.assertTrue(np.isfinite(action).all())
        np.testing.assert_array_equal(action, 0.)

    def test_gpu_positive_forwards_actual_feasibility_and_fresh_source_clocks(self):
        n = 2
        arrays = self.api.task.task_arrays([self.task("release", i) for i in range(n)],
            self.bank["fixture_metadata"]["scene"], self.api.layout.HOLD_ORDER)
        metrics = dict(applied_forces_N=np.zeros((n, 4, 3)), endpoint_forces_N=np.zeros((n, 4, 3)),
            active_contacts=np.ones((n, 4), bool), force_ratios=np.ones((n, 4)),
            applied_support_valid=np.zeros(n, bool), endpoint_support_valid=np.zeros(n, bool),
            source_window_s=np.zeros(n), separation_samples=np.zeros(n), landing_samples=np.zeros(n),
            target_distance_m=np.ones(n), target_reference_feasible=np.zeros(n, bool), task_window_s=np.zeros(n),
            applied_target_reference_feasible=np.zeros(n, bool), endpoint_target_reference_feasible=np.zeros(n, bool),
            root_region_outside_distance_m=np.full(n, .04), reach_excess_m=np.full(n, .06),
            root_goal_delta_m=np.zeros((n, 3)), root_half_size_m=np.zeros((n, 3)), root_region_required=np.zeros(n, bool))
        endpoint = S(site_xpos=np.zeros((n, 4, 3)))
        env = S(controller="task_space", nworld=n, task_data=arrays, effectors=np.arange(4),
            _bank_qpos=np.asarray([s["qpos"] for s in self.bank["starts"]]), forward=lambda data: endpoint,
            measure=lambda *args: S(hand_active=np.ones((n, 2), int)), _stable=lambda data: np.ones(n, bool))
        state = S(metrics=metrics, data=S(qpos=np.zeros((n, 32))), commands=self.feedback(n)["commands"],
            rate=np.zeros((n, 25)), start_index=np.arange(n), assigned=np.zeros((n, 4), int),
            goals=np.zeros((n, 4), int), moving=np.arange(n))
        captured = []
        def control(arrays, feedback, **kwargs):
            captured.append(deepcopy(feedback))
            return np.zeros((n, 26))
        with patch.object(self.api.control, "positive_action", side_effect=control):
            positive = w._positive(backend(), env, state)
            positive(state)
            metrics["source_window_s"][:] = .02
            metrics["target_reference_feasible"][:] = True
            metrics["applied_target_reference_feasible"][:] = True
            metrics["endpoint_target_reference_feasible"][:] = True
            positive(state)
        np.testing.assert_array_equal(captured[0]["source_window_s"], 0.)
        np.testing.assert_array_equal(captured[0]["target_reference_feasible"], False)
        np.testing.assert_array_equal(captured[1]["source_window_s"], .02)
        np.testing.assert_array_equal(captured[1]["target_reference_feasible"], True)
        np.testing.assert_array_equal(captured[1]["root_region_outside_distance_m"], .04)
        np.testing.assert_array_equal(captured[1]["reach_excess_m"], .06)
        self.assertEqual(captured[1]["root_goal_delta_m"].shape, (n, 3))
        self.assertEqual(captured[1]["root_half_size_m"].shape, (n, 3))
        env.controller = "task_space_brake"
        metrics["positive_brake_ready"] = np.array([False, True])
        with patch.object(self.api.brake, "positive_action", side_effect=control):
            w._positive(backend(), env, state)(state)
        np.testing.assert_array_equal(captured[-1]["positive_brake_ready"], [False, True])

    def test_edge_factory_and_gpu_proof_are_separate_from_task_and_nn_gates(self):
        bank = self.edge_bank()
        c = self.c | dict(operation="edge_gpu", probe_limb="LF", edge_side="medial", edge_roll_deg=5,
            nworld=1, bank_job="edge", task_list=[self.task()])
        w._bank_identity(bank, c)
        self.assertNotEqual(w._physical_signature(bank), w._physical_signature(self.bank))
        with self.assertRaisesRegex(ValueError, "Edge-only"):
            w._preflight(self.c, bank, self.budget)
        factories = []
        class EdgeEnv(FakeEnv):
            edge_measured = True
            def __init__(self, **kwargs):
                factories.append(kwargs["factory"])
                super().__init__(**kwargs)
            def step(self, state, action):
                after = super().step(state, action)
                m = after.metrics
                if self.edge_measured:
                    m.update(edge_window_s=after.ticks*.002-.002,
                        edge_min_sole_load_N=np.full(self.nworld, bank["edge_probe"]["minimum_load_N"]),
                        edge_fraction_min=np.ones(self.nworld)*.7, edge_centroid_min=np.ones(self.nworld)*.5,
                        edge_sample_valid=np.ones(self.nworld, bool), edge_qualified=after.ticks >= 251)
                return after
        b = backend()
        b.Env, b.edge_fixture = EdgeEnv, Mock(side_effect=AssertionError("Fake Env must not compile its factory"))
        self.budget.job["quota"]["policy_decisions"] = 1200
        with patch.object(w, "load_bank", return_value=bank), patch.object(w, "_device", return_value=b), \
                patch.object(w, "_positive", return_value=lambda state: np.zeros((1, 26))):
            report = w.edge_gpu(c, self.budget, self.root, S())
        self.assertTrue(report["edge_qualified"])
        self.assertFalse(report["training_gate"])
        self.assertFalse(report["NN_training_supported"])
        self.assertEqual(factories[0].args, (bank,))
        self.assertIs(factories[0].func, b.edge_fixture)
        self.assertEqual(len(report["trials"]["zero"]["metrics"]), 1)
        self.assertEqual(self.budget.actual["policy_decisions"], 1200)
        failed_output = self.root/"failed-edge"
        failed_output.mkdir()
        EdgeEnv.edge_measured = False
        self.budget.actual["policy_decisions"] = 0
        with patch.object(w, "load_bank", return_value=bank), patch.object(w, "_device", return_value=b), \
                patch.object(w, "_positive", return_value=lambda state: np.zeros((1, 26))):
            failed = w.edge_gpu(c, self.budget, failed_output, S())
        self.assertTrue(failed["trials"]["positive"]["metrics"][0]["task_success"])
        self.assertFalse(failed["edge_qualified"])

    def test_edge_bank_producer_is_strictly_scoped_and_probe_mismatch_is_pre_device(self):
        bank = self.edge_bank()
        job, supervisor = self.producer("pose_opt", "edge_author", {"bank.json": bank})
        c = self.c | dict(operation="edge_gpu", bank_job=job["id"], probe_limb="RF", edge_side="medial", edge_roll_deg=5)
        self.assertEqual(w.load_bank(c, supervisor), bank)
        with patch.object(w, "_device", side_effect=AssertionError("No device for mismatched edge bank")):
            with self.assertRaisesRegex(ValueError, "differ"):
                w.edge_gpu(c, self.budget, self.root, supervisor)
        job["config"]["operation"] = "author"
        with self.assertRaisesRegex(HardViolation, "fingerprint"):
            w.load_bank(c, supervisor)

    def test_prior_bc_cross_abi_and_physical_binding_are_checked_before_device(self):
        _, spec = w._spec(self.c, self.bank)
        job, _ = self.sealed_checkpoint("prior", spec=spec, bc_attempts=1)
        supervisor = S(directory=self.root, get=lambda identity: job, integrity=Mock())
        c = self.c | dict(prior_job="prior", prior_checkpoint="checkpoint")
        with self.assertRaisesRegex(ValueError, "BC"):
            w._prior_checkpoint(c, supervisor, self.bank, spec)
        with patch.object(w, "load_bank", return_value=self.bank), patch.object(w, "_admission", return_value={}), \
                patch.object(w, "_device", side_effect=AssertionError("No device before prior BC proof")):
            with self.assertRaisesRegex(ValueError, "BC"):
                w._gpu(c | dict(operation="evaluate"), self.budget, self.root, supervisor)
        contract = w.binding(FakeEnv(6, self.bank, [self.task()]))
        contract["observation"]["size"] = 718
        old_job, old_manifest = self.sealed_checkpoint("old", contract=contract)
        supervisor.get = lambda identity: old_job
        old = w._prior_checkpoint(c | dict(prior_job="old"), supervisor, self.bank, spec)
        self.assertIsNone(old["checkpoint"])
        self.assertEqual(old["comparison"]["status"], "UNAVAILABLE")
        self.assertEqual(old["comparison"]["state_sha256"], old_manifest["state_sha256"])
        wrong = deepcopy(spec)
        wrong["physical_signature_sha256"] = "0"*64
        other_job, _ = self.sealed_checkpoint("wrong", spec=wrong)
        supervisor.get = lambda identity: other_job
        with self.assertRaisesRegex(ValueError, "qualification"):
            w._prior_checkpoint(c | dict(prior_job="wrong"), supervisor, self.bank, spec)

    def test_packet_only_prior_resolves_authenticated_checkpoint_and_train_still_requires_name(self):
        _, spec = w._spec(self.c, self.bank)
        source, manifest = self.sealed_checkpoint("prior-source", spec=spec)
        packet = self.sealed_packet("prior-packet", source, manifest, spec)
        jobs = {job["id"]: job for job in (source, packet)}
        supervisor = S(directory=self.root, get=lambda identity: jobs[identity], integrity=Mock())
        for request in (dict(prior_job=packet["id"]), dict(prior_job=packet["id"], prior_checkpoint=None)):
            with self.subTest(request=request):
                prior = w._prior_checkpoint(self.c | request, supervisor, self.bank, spec)
                self.assertEqual(prior["checkpoint"][0], Path(source["output"])/"checkpoint")
                self.assertEqual(prior["checkpoint"][1], manifest)
                self.assertEqual(prior["packet_ref"]["job"], packet["id"])
                self.assertEqual(prior["comparison"]["status"], "AVAILABLE")
        with self.assertRaisesRegex(ValueError, "bounded checkpoint"):
            w._prior_checkpoint(self.c | dict(prior_job=source["id"]), supervisor, self.bank, spec)
        with self.assertRaisesRegex(ValueError, "bind an actual"):
            w._prior_checkpoint(self.c | dict(prior_job=packet["id"], prior_checkpoint="different"), supervisor, self.bank, spec)
        bad = dict(packet, id="bad-mode", config=dict(mode="native_qual", operation="native"))
        supervisor.get = Mock(return_value=bad)
        with self.assertRaisesRegex(ValueError, "expected|producer"):
            w._prior_checkpoint(self.c | dict(prior_job="bad-mode"), supervisor, self.bank, spec)
        supervisor.get.assert_called_once_with("bad-mode")

    def test_packet_only_prior_does_not_weaken_receipt_state_config_abi_or_bc_proofs(self):
        _, spec = w._spec(self.c, self.bank)
        source, manifest = self.sealed_checkpoint("prior-source", spec=spec)
        jobs = {source["id"]: source}
        supervisor = S(directory=self.root, get=lambda identity: jobs[identity], integrity=Mock())
        mutations = (
            lambda p: p.__setitem__("state_sha256", "0"*64),
            lambda p: p["source_checkpoint"].__setitem__("manifest_sha256", "0"*64),
            lambda p: p["source_checkpoint"].__setitem__("checkpoint", "../checkpoint"),
            lambda p: p["source_manifest"]["config"].__setitem__("learning_rate", .01),
            lambda p: p["contracts"]["observation"].__setitem__("size", 718),
            lambda p: p.__setitem__("stats_adaptation", True),
            lambda p: p.__setitem__("physical_signature_sha256", "0"*64))
        for index, mutate in enumerate(mutations):
            with self.subTest(mutation=index):
                job = self.sealed_packet(f"packet-{index}", source, manifest, spec)
                jobs[job["id"]] = job
                path = Path(job["output"])/"frozen-prior.json"
                value = w._read(path)
                mutate(value)
                path.unlink()
                w._write(path, value)
                job["details"]["files"][path.name] = w._sha(path)
                with patch.object(w, "_device", side_effect=AssertionError("No device for invalid prior receipt")):
                    with self.assertRaises(ValueError):
                        w._prior_checkpoint(self.c | dict(prior_job=job["id"]), supervisor, self.bank, spec)
        bad_source, bad_manifest = self.sealed_checkpoint("bc-source", spec=spec, bc_attempts=1)
        bad_packet = self.sealed_packet("bc-packet", bad_source, bad_manifest, spec)
        jobs.update({job["id"]: job for job in (bad_source, bad_packet)})
        with self.assertRaisesRegex(ValueError, "BC"):
            w._prior_checkpoint(self.c | dict(prior_job=bad_packet["id"]), supervisor, self.bank, spec)
        valid = self.sealed_packet("tampered-packet", source, manifest, spec)
        jobs[valid["id"]] = valid
        (Path(valid["output"])/"frozen-prior.npz").write_bytes(b"tampered raw state after seal")
        with self.assertRaisesRegex(HardViolation, "Changed producer artifact"):
            w._prior_checkpoint(self.c | dict(prior_job=valid["id"]), supervisor, self.bank, spec)

    def test_real_numeric_prior_export_four_frozen_arms_and_video_packet_verification(self):
        from scripts import contact_task_video as video
        task = self.task("unload", 2)
        c = self.c | dict(operation="evaluate", mode="gpu_eval", task_list=[self.task(), task]*3,
            checkpoint_job="candidate", checkpoint="checkpoint", bank_job="bank",
            prior_job="earlier", prior_checkpoint="checkpoint", trace_job="preserved-not-repurposed")
        bank = deepcopy(self.bank)
        bank["physical_signature_sha256"] = w._physical_signature(bank)
        _, spec = w._spec(c, bank)
        earlier, prior_manifest = self.sealed_checkpoint("earlier", spec=spec, weight=-.2)
        candidate, candidate_manifest = self.sealed_checkpoint("candidate", spec=spec, weight=.2)
        jobs = {job["id"]: job for job in (earlier, candidate)}
        supervisor = S(directory=self.root, get=lambda identity: jobs[identity], integrity=Mock())
        packet_output = self.root/"packet"
        packet_output.mkdir()
        export = c | dict(operation="export", mode="pose_opt", decisions=0)
        self.budget.job.update(id="packet", config=export, output=str(packet_output))
        with patch.object(w, "load_bank", return_value=bank), patch.object(w, "_admission", return_value={}), \
                patch.object(w, "_device", side_effect=AssertionError("Packet export is pure")):
            exported = w.export_prior(export, self.budget, packet_output, supervisor)
        self.assertEqual(self.budget.actual["optimizer_updates"], 0)
        self.assertEqual(w._sha(packet_output/"frozen-prior.npz"), prior_manifest["state_sha256"])
        jobs["packet"] = sealed_receipts(dict(id="packet", state="succeeded", config=export, output=str(packet_output), details=dict(files={
            name: w._sha(packet_output/name) for name in ("frozen-prior.json", "frozen-prior.npz")})))
        c = c | dict(prior_job="packet", prior_checkpoint=None)
        b = backend()
        b.Env = FakeEnv
        Frozen = namedtuple("Frozen", "bc_attempts bc_accepted bc_samples weight stats")
        loaded, calls = [], []
        def load(path, *, expected_contracts):
            manifest = w._read(path/"manifest.json")
            self.assertEqual(expected_contracts, manifest["contracts"])
            with np.load(path/"state.npz", allow_pickle=False) as archive:
                weight = float(archive["leaf_0000"][0, 0])
            learner = Frozen(0, 0, 0, weight, dict(count=7., mean=np.ones(636)))
            loaded.append(learner)
            return learner, S(**manifest["config"]), manifest
        def infer(learner, obs, *, config):
            calls.append(learner.weight)
            return np.broadcast_to(np.r_[np.full(9, learner.weight), np.zeros(17)], (6, 26))
        b.g = S(PPOConfig=lambda **kwargs: S(**kwargs), load_checkpoint=load, infer=infer)
        output = self.root/"evaluation"
        output.mkdir()
        self.budget.job.update(id="evaluation", config=c, output=str(output))
        self.budget.job["quota"]["policy_decisions"] = 8*600*6
        with patch.object(w, "load_bank", return_value=bank), patch.object(w, "_admission", return_value={}), \
                patch.object(w, "_device", return_value=b), patch.object(w, "_positive", return_value=lambda state:
                    np.broadcast_to(np.r_[np.full(9, .1), np.zeros(17)], (6, 26))):
            report = w._gpu(c, self.budget, output, supervisor)
        self.assertTrue(report["complete"])
        self.assertEqual(report["prior_comparison"]["status"], "AVAILABLE")
        self.assertEqual(set(report["arms"]), {"zero", "positive", "ppo", "frozen_prior"})
        self.assertEqual(report["arms"]["frozen_prior"]["prior_packet"], exported["prior_packet"])
        self.assertEqual(self.budget.actual["policy_decisions"], 8*600*6)
        self.assertTrue(any(weight > 0 for weight in calls))
        self.assertTrue(any(weight < 0 for weight in calls))
        self.assertEqual(c["trace_job"], "preserved-not-repurposed")
        self.assertTrue(all(learner.stats["count"] == 7. for learner in loaded))
        for learner in loaded:
            np.testing.assert_array_equal(learner.stats["mean"], 1.)
        panels, _, observation, _ = video._panels(c | dict(candidate=1), c, report, bank, output/"traces.npz", self.budget)
        self.assertEqual(len(panels), 4)
        self.assertEqual(observation["size"], 636)
        verified = video._prior(report, supervisor, self.budget, dict(input_sha256={}))
        self.assertEqual(verified["status"], "AVAILABLE")
        self.assertEqual(verified["state_sha256"], prior_manifest["state_sha256"])
        self.assertEqual(w._sha(Path(candidate["output"])/"checkpoint/state.npz"), candidate_manifest["state_sha256"])
        direct = w._prior_checkpoint(c | dict(prior_job="earlier", prior_checkpoint="checkpoint"), supervisor, bank, spec)
        self.assertEqual(direct["checkpoint"][1]["state_sha256"], prior_manifest["state_sha256"])
        self.assertIsNone(direct["packet_ref"])

    def test_edge_author_is_a_lazy_native_hook_only(self):
        from scripts import contact_task_campaign as campaign
        output = self.root/"current"
        output.mkdir()
        c = self.c | dict(operation="edge_author", mode="pose_opt")
        self.budget.job.update(config=c, output=str(output))
        module = ModuleType("scripts.contact_task_native")
        module.edge_author = Mock(return_value=dict(complete=True, training_gate=False))
        with patch.dict(campaign.OPERATIONS, edge_author="pose_opt"), patch.dict(sys.modules, {module.__name__: module}), \
                patch.object(w, "_device", side_effect=AssertionError("No GPU handoff for static authoring")):
            report = w.run(c, self.budget, output, self.supervisor)
        self.assertFalse(report["training_gate"])
        module.edge_author.assert_called_once()

    def test_legacy_hooks_are_lazy_preserve_original_schema_and_never_enter_new_abi(self):
        output = self.root/"current"
        output.mkdir()
        supervisor = self.supervisor
        module = ModuleType("scripts.contact_task_legacy")
        results = {name: dict(schema="original_legacy_recording", observation_size=459,
            complete=True, original_state=np.arange(4.)) for name in ("run", "import_recording", "legacy_video")}
        for name, result in results.items():
            setattr(module, name, Mock(return_value=result))
        with patch.dict(sys.modules, {module.__name__: module}), \
                patch.object(w, "_gpu", side_effect=AssertionError("No new task environment for legacy data")), \
                patch.object(w, "_device", side_effect=AssertionError("No new ABI backend for legacy data")), \
                patch.object(w, "_pure", side_effect=AssertionError("No 459/718-to-636 conversion")):
            for operation, mode, hook in (("legacy_probe", "gpu_validate", "run"),
                    ("import", "pose_opt", "import_recording"), ("legacy_video", "video_export", "legacy_video")):
                c = self.c | dict(operation=operation, mode=mode, task_list=None, model_variant="legacy")
                self.budget.job.update(config=c, output=str(output))
                result = w.run(c, self.budget, output, supervisor)
                self.assertIs(result, results[hook])
                self.assertEqual(result["observation_size"], 459)
                getattr(module, hook).assert_called_once_with(c, self.budget, output, supervisor)
            self.budget.check.side_effect = RuntimeError("STOP")
            with self.assertRaisesRegex(RuntimeError, "STOP"):
                w.run(c, self.budget, output, supervisor)
            self.assertEqual(module.legacy_video.call_count, 1)

    def test_static_edge_sample_is_not_a_sustained_edge_qualification(self):
        probe = self.edge_bank()["edge_probe"]
        sample = self.api.edge.edge_measurement([[.032, 0., -.018]], [probe["minimum_load_N"]],
            [0., 0., 0.], np.eye(3), [.04, .095, .018], probe,
            body_weight_N=probe["minimum_load_N"]/.15, support_valid=True, friction_valid=True, slip_m_s=0., stable=True)
        self.assertTrue(sample["static_qualified_sample"])
        self.assertNotIn("qualified_sample", sample)
        self.assertNotIn("edge_qualified", sample)

    def test_rest_region_qualification_requires_both_actual_root_epochs(self):
        region = next(task["root_region"] for task in self.api.layout.contract()["tasks"] if task["id"] == "A_rest")
        task = self.task() | dict(root_region=region)
        c = self.c | dict(task_list=[task])
        _, spec = w._spec(c, self.bank)
        env = FakeEnv(6, self.bank, [task])
        with patch.object(w, "_positive", return_value=lambda state: np.zeros((6, 26))):
            trials, _ = w._trials(backend(), env, c, spec, self.budget, {})
        for arm, trial in trials.items():
            for row in trial["metrics"]:
                acquired = arm == "positive" or row["start_id"] == "fake_nominal"
                row.update(task_success=acquired, applied_root_region_inside=acquired, endpoint_root_region_inside=acquired)
        qualified = w._qualification(spec, self.bank, trials)
        self.assertTrue(qualified["training_gate"])
        self.assertEqual(sum(row["nontrivial"] for row in qualified["source_evidence"]), 2)
        trials["positive"]["metrics"][2]["applied_root_region_inside"] = False
        self.assertFalse(w._qualification(spec, self.bank, trials)["training_gate"])
        self.assertEqual(len(trials["positive"]["metrics"]), 6)


class SealedProducerIntegrationTests(unittest.TestCase):
    """Real lifecycle/SQL only inside a synthetic temp authority; never dispatch."""

    def setUp(self):
        from scripts import contact_task_campaign as campaign
        self.campaign, self.stage, self.long = campaign, campaign.stage, campaign.long
        temp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        connect = sqlite3.connect
        def temporary_connect(database, *args, **kwargs):
            name = os.fspath(database)
            if not name.startswith((str(self.root)+"/", self.root.as_uri()+"/")):
                raise AssertionError("No non-temporary account SQL: "+name)
            return connect(database, *args, **kwargs)
        self.enterContext(patch.object(sqlite3, "connect", side_effect=temporary_connect))
        self.enterContext(patch.object(builtins, "__import__", side_effect=guarded_import))
        self.enterContext(patch.object(self.stage.subprocess, "Popen", side_effect=AssertionError("No process/worker/engine launch")))
        self.enterContext(patch.object(self.long.shutil, "which", side_effect=AssertionError("No GPU/helper query")))
        account = self.stage.Supervisor._account
        def temporary_account(owner, *args, **kwargs):
            if not Path(owner.directory).is_relative_to(self.root):
                raise AssertionError("No real or stopped account access")
            return account(owner, *args, **kwargs)
        self.enterContext(patch.object(self.stage.Supervisor, "_account", temporary_account))
        self.source = self.root/"synthetic.py"
        self.source.write_bytes(b"# Synthetic source, never executed.\n")
        self.inventory = {self.source.name: w._sha(self.source)}
        self.enterContext(patch.object(self.stage, "source_inventory", side_effect=lambda: dict(self.inventory)))
        self.enterContext(patch.object(self.long, "ROOT", self.root))
        memory = dict(total_bytes=64*campaign.GIB, effective_limit_bytes=64*campaign.GIB,
            available_bytes=38*campaign.GIB, cgroups=[])
        self.enterContext(patch.object(self.long, "memory_snapshot", return_value=memory))
        sentinel = self.root/"historical-sentinel"
        sentinel.write_bytes(b"Synthetic history pin, not a real campaign.\n")
        rules = campaign.RESOURCE_AUTHORITY | dict(authorization_id=campaign.AUTH_ID,
            worker_module=campaign.Supervisor.worker_module, quota_contract=campaign.QUOTA_CONTRACT,
            quota_version=campaign.QUOTA_VERSION, quota_formula=campaign.QUOTA_FORMULA,
            config_defaults=campaign.CONFIG_DEFAULTS, observation_contract=campaign.OBSERVATION_CONTRACT,
            unit_test_only=True, approval=dict(by="user", approved=True, evidence="Temporary offline test only"),
            native_authorized=True, gpu_physics_authorized=True, training_authorized=True,
            bc_authorized=False, cloud_authorized=False, push_authorized=False, merge_authorized=False, cost_usd=0,
            old_account_sha256={str(sentinel): w._sha(sentinel)})
        authorization = self.root/"synthetic-authorization.json"
        self.stage.write_json(authorization, rules)
        self.s = campaign.Supervisor(self.root/"synthetic-runs", authorization)
        self.parent = self.s.reserve(dict(operation="author", mode="pose_opt", updates=0), 8)
        self.output = Path(self.parent["output"])
        # Opaque synthetic bank/model payloads: receipt tests claim no pose or physics qualification.
        self.stage.write_json(self.output/"bank.json", dict(schema="contact_task_bank_v1", starts=[], physical_qualified=False))
        with (self.output/"model.xml").open("x") as stream:
            stream.write("<mujoco><worldbody/></mujoco>\n")
        self.stage.write_json(self.output/"result.json", dict(schema="stage1_result_v1", complete=True,
            status="SYNTHETIC_ADMISSION_ONLY", actual_resources=dict(self.stage.ZERO)))
        self.parent = self.s.close(self.parent["id"], "succeeded", verified_end=True)
        self.assertEqual(self.parent["state"], "succeeded")
        self.assertFalse(self.parent["details"].get("hard_limit"))
        # This is the launcher's post-closeout receipt, intentionally outside its own seal.
        self.stage.write_json(self.output/"supervisor.json", self.parent)
        self.assertNotIn("supervisor.json", self.parent["details"]["files"])

    def test_sealed_parent_with_launcher_receipt_and_historical_sources_is_readable_without_stop(self):
        self.assertFalse((self.s.directory/"STOP.json").exists())
        with patch.object(self.s, "integrity", side_effect=AssertionError("Never run a live-output guard on a sealed parent")):
            actual = w._producer(self.s, self.parent["id"], ("pose_opt",), ("bank.json", "model.xml"))
        self.assertEqual(actual, self.parent)
        self.source.write_bytes(b"# Later source bytes; parent archive stays historical.\n")
        self.inventory = {self.source.name: w._sha(self.source)}
        with patch.object(self.s, "integrity", side_effect=AssertionError("No current-inventory comparison for historical producer")):
            self.assertEqual(w._producer(self.s, self.parent["id"], ("pose_opt",), ("bank.json",))["id"], self.parent["id"])
        self.assertFalse((self.s.directory/"STOP.json").exists())
        self.assertIsNone(self.stage.stop_reason(self.s.directory))

    def test_live_child_precreated_launcher_receipt_still_hard_stops_before_any_native_route(self):
        with self.assertRaisesRegex(self.stage.HardViolation, "must not precreate supervisor.json"):
            self.s.integrity(self.parent)
        contacts = {limb: limb.lower() for limb in ("LEFT_HAND", "RIGHT_HAND", "LEFT_FOOT", "RIGHT_FOOT")}
        task = dict(schema="contact_task_v1", id="synthetic-rest", operation="rest", moving_limb=None,
            target_hold=None, source_contacts=contacts, required_during=list(contacts), desired_after=contacts,
            desired_force_ratio=1., stable_window_s=.5, target_tolerance_m=.01, target_landing_required=False)
        child = self.s.reserve(dict(operation="native", mode="native_qual", bank_job=self.parent["id"],
            task_list=[task], decisions=60), 8)
        self.s.integrity(child)
        child_output = Path(child["output"])
        self.stage.write_json(child_output/"supervisor.json", dict(forbidden="worker-created"))
        with self.assertRaisesRegex(self.stage.HardViolation, "must not precreate supervisor.json"):
            self.s.integrity(child)
        budget = S(job=child, actual=dict(self.stage.ZERO), check=Mock(), charge=Mock())
        with patch.object(w.importlib, "import_module", side_effect=AssertionError("No Native/legacy module import")) as imports, \
                patch.object(w, "_device", side_effect=AssertionError("No backend")) as device:
            try:
                w.run(child["config"], budget, child_output, self.s)
            except self.stage.HardViolation as exc:
                self.assertIn("must not precreate supervisor.json", str(exc))
                # Emulate only the dispatch exception handler, never dispatch/prove/launch a worker.
                self.s.record_hard_stop(child["id"], "Stage1 worker: "+str(exc))
            else:
                self.fail("Live child output guard was weakened")
            imports.assert_not_called()
            device.assert_not_called()
        budget.charge.assert_not_called()
        self.assertEqual(budget.actual, self.stage.ZERO)
        stopped = (self.s.directory/"STOP.json").read_bytes()
        self.assertIn(b"must not precreate supervisor.json", stopped)
        self.assertTrue(self.s.get(child["id"])["hard_limit"])
        self.assertEqual((self.s.directory/"STOP.json").read_bytes(), stopped)

    def test_requested_artifact_tamper_and_unsealed_launcher_metadata_are_hard_violations(self):
        with self.assertRaisesRegex(self.stage.HardViolation, "unsealed"):
            w._producer(self.s, self.parent["id"], ("pose_opt",), ("supervisor.json",))
        (self.output/"bank.json").write_bytes(b"changed input bank\n")
        with self.assertRaisesRegex(self.stage.HardViolation, "Changed producer artifact"):
            w._producer(self.s, self.parent["id"], ("pose_opt",), ("bank.json",))

    def test_sealed_archive_manifest_and_result_cannot_be_omitted_or_rebound(self):
        original = deepcopy(self.parent)
        for name in ("source.zip", "sourcezip.json", "result.json"):
            changed = deepcopy(original)
            changed["details"]["files"].pop(name)
            with self.s.db() as db:
                self.s._put(db, changed)
            with self.subTest(name=name), self.assertRaisesRegex(self.stage.HardViolation, "unsealed"):
                w._producer(self.s, changed["id"], ("pose_opt",), ("bank.json",))
        path = self.output/"sourcezip.json"
        path.chmod(0o600)
        value = self.stage.read_json(path)
        value["sources"] = {"different.py": "0"*64}
        path.unlink()
        self.stage.write_json(path, value)
        changed = deepcopy(original)
        changed["details"]["files"]["sourcezip.json"] = w._sha(path)
        with self.s.db() as db:
            self.s._put(db, changed)
        with self.assertRaisesRegex(self.stage.HardViolation, "archive/manifest binding"):
            w._producer(self.s, changed["id"], ("pose_opt",), ("bank.json",))

    def test_wrong_account_parent_and_nested_hard_flags_are_not_accepted(self):
        wrong_account = S(directory=self.root/"not-this-account", get=self.s.get)
        with self.assertRaisesRegex(self.stage.HardViolation, "cross-account"):
            w._producer(wrong_account, self.parent["id"], ("pose_opt",), ("bank.json",))
        changed = deepcopy(self.parent)
        changed["details"]["hard_limit"] = True
        with self.s.db() as db:
            self.s._put(db, changed)
        with self.assertRaisesRegex(self.stage.HardViolation, "hard-stopped"):
            w._producer(self.s, changed["id"], ("pose_opt",), ("bank.json",))

    def test_capture_manifest_missing_result_and_aliased_artifacts_remain_rejected(self):
        result = self.output/"result.json"
        original = result.read_bytes()
        result.unlink()
        with self.assertRaises(self.stage.HardViolation):
            w._producer(self.s, self.parent["id"], ("pose_opt",))
        result.write_bytes(original)
        alias = self.output/"bank-alias.json"
        alias.symlink_to(self.output/"bank.json")
        with self.assertRaisesRegex(self.stage.HardViolation, "Noncanonical"):
            w._producer(self.s, self.parent["id"], ("pose_opt",), (alias.name,))
        os.link(self.output/"bank.json", self.output/"bank-hardlink.json")
        with self.assertRaises(self.stage.HardViolation):
            w._producer(self.s, self.parent["id"], ("pose_opt",), ("bank.json",))

    def test_normalized_get_fingerprint_hard_flags_and_wrong_parent_modes_remain_rejected(self):
        with self.assertRaises(ValueError):
            w._producer(self.s, self.parent["id"], ("gpu_validate",), ("bank.json",))
        original = deepcopy(self.parent)
        for update, message in ((dict(fingerprint="0"*64), "fingerprint"), (dict(hard_limit=True), "hard-stopped")):
            changed = original | update
            with self.s.db() as db:
                self.s._put(db, changed)
            with self.assertRaisesRegex(self.stage.HardViolation, message):
                w._producer(self.s, changed["id"], ("pose_opt",), ("bank.json",))
        changed = deepcopy(original)
        changed["config"].pop("controller")
        with self.s.db() as db:
            self.s._put(db, changed)
        with self.assertRaises(self.stage.HardViolation):
            w._producer(self.s, changed["id"], ("pose_opt",), ("bank.json",))
        self.assertTrue((self.s.directory/"STOP.json").exists())


class RunnerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.directory = self.root/"virgin"
        self.requests = []
        self.jobs = []
        self.remaining = 86400
        self.supervisor = S(directory=self.directory, rules=dict(aggregate_runtime_s=86400, unit_test_only=True),
            validate_config=lambda c: c, reserve=self.reserve, execute=self.execute,
            status=lambda: dict(halt_reason=None, jobs=self.jobs, remaining_unreserved_runtime_s=self.remaining))
        self.c = dict(operation="train", mode="gpu_train", controller="task_space")
        self.run_campaign = runner.run
        self.bad_abi = self.stop = self.corrupt = self.bc = False
        self.enterContext(patch.object(sqlite3, "connect", side_effect=AssertionError("No accounts")))
        self.enterContext(patch.object(builtins, "__import__", side_effect=guarded_import))

    def reserve(self, config, cap):
        self.requests.append(deepcopy(config))
        return config

    def execute(self, config):
        self.directory.mkdir(exist_ok=True)
        name = "job"+str(len(self.jobs))
        output = self.directory/name
        output.mkdir()
        checkpoint = output/"checkpoint"
        contract = dict(model_abi=dict(family=w.FAMILY), observation=dict(id=w.OBSERVATION, size=459 if self.bad_abi else 636),
            action=dict(id=w.ABI, active_actions=9))
        numeric_checkpoint(checkpoint, contract, bc_attempts=int(self.bc))
        w._write(output/"result.json", dict(complete=True, status="PLANNED_CYCLES_COMPLETED", final_checkpoint="checkpoint"))
        files = {str(p.relative_to(output)): w._sha(p) for p in (checkpoint/"state.npz", checkpoint/"manifest.json", output/"result.json")}
        job = dict(id=name, state="succeeded", config=config, output=str(output), details=dict(files=files))
        self.jobs.append(job)
        if self.stop:
            w._write(self.directory/"STOP.json", dict(reason="synthetic STOP"))
        if self.corrupt:
            (checkpoint/"state.npz").write_bytes(b"changed sealed state")
        return job

    def test_virgin_safe_sealed_closed_jobs_continue_exact_new_checkpoint(self):
        self.assertFalse(self.directory.exists())
        result = self.run_campaign(self.c, jobs=2, runtime_cap_s=8, supervisor=self.supervisor)
        self.assertEqual(len(result), 2)
        self.assertEqual(self.requests[1]["checkpoint_job"], "job0")
        self.assertEqual(self.requests[1]["checkpoint"], "checkpoint")
        self.assertEqual(self.requests[1]["variant"], 0)

    def test_all_stop_bad_seal_and_cross_abi_are_fatal_without_continuation(self):
        for flag in ("stop", "corrupt", "bad_abi", "bc"):
            with self.subTest(flag=flag):
                directory = self.root/flag
                self.directory = self.supervisor.directory = directory
                self.jobs.clear()
                self.requests.clear()
                setattr(self, flag, True)
                with self.assertRaises(RuntimeError):
                    self.run_campaign(self.c, jobs=2, runtime_cap_s=8, supervisor=self.supervisor)
                self.assertEqual(len(self.requests), 1)
                setattr(self, flag, False)

    def test_remaining_budget_does_not_reserve_or_launch(self):
        self.directory.mkdir()
        self.remaining = 7
        self.assertEqual(self.run_campaign(self.c, jobs=2, runtime_cap_s=8, supervisor=self.supervisor), [])
        self.assertEqual(self.requests, [])

    def test_selected_scope_is_blocked_before_runner_reservation(self):
        self.directory.mkdir()
        w._write(self.directory/"POLICY_SELECTED.json", dict(selection="synthetic"))
        selected = dict(categories=[dict(operation="unload", moving_limb="LEFT_HAND")])
        request = self.c | dict(task_list=[dict(operation="unload", moving_limb="LEFT_HAND")])
        with patch.object(w, "_selected", return_value=selected):
            with self.assertRaisesRegex(RuntimeError, "no reservation"):
                self.run_campaign(request, runtime_cap_s=8, supervisor=self.supervisor)
        self.assertEqual(self.requests, [])


class AutonomousRunnerTests(RunnerTests):
    def setUp(self):
        super().setUp()
        self.run_campaign = autonomous_runner.run
        self.supervisor.authorization_id = autonomous.AUTH_ID
        self.supervisor.worker_module = autonomous.WORKER_MODULE

    def test_default_constructs_only_new_supervisor_and_reuses_guarded_runner(self):
        from scripts import autonomous_contact_task_campaign as campaign
        from scripts import contact_task_campaign as old
        with patch.object(campaign, "Supervisor", return_value=self.supervisor) as constructor, \
                patch.object(old, "Supervisor", side_effect=AssertionError("Never construct the old account")):
            result = self.run_campaign(self.c, jobs=2, runtime_cap_s=8)
        constructor.assert_called_once_with()
        self.assertEqual(len(result), 2)
        self.assertEqual(self.requests[1]["checkpoint_job"], "job0")

    def test_wrong_authority_and_unsupported_requests_never_reserve(self):
        from scripts import autonomous_contact_task_campaign as campaign
        for request, error in ((self.c | dict(perturb=True), ValueError),
                (self.c | dict(phase="qualified_randomization"), NotImplementedError)):
            with self.subTest(request=request), \
                    patch.object(campaign, "Supervisor", side_effect=AssertionError("No account construction")), \
                    self.assertRaises(error):
                self.run_campaign(request)
        with patch.object(self.supervisor, "authorization_id", "macro2-task-driven-support-v1"), \
                self.assertRaisesRegex(ValueError, "autonomous"):
            self.run_campaign(self.c, supervisor=self.supervisor)
        self.assertEqual(self.requests, [])


class CpuLearnerSmokeTests(unittest.TestCase):
    def test_real_cpu_636_learner_collects_only_fake_training_carrier_steps(self):
        import importlib.util
        if any(importlib.util.find_spec(name) is None for name in ("jax", "optax")):
            self.skipTest("Optional CPU learner dependencies are not installed")
        def cpu_import(name, globals=None, locals=None, fromlist=(), level=0):
            if (name.split(".")[0] in ("mujoco", "warp", "torch", "boulder_v1", "OpenGL")
                    or name.startswith("jax_plugins.")):
                raise AssertionError("No physics/backend package in CPU learner smoke: "+name)
            return IMPORT(name, globals, locals, fromlist, level)
        with patch.dict(os.environ, JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES=""), \
                patch.object(builtins, "__import__", side_effect=cpu_import), \
                patch.object(sqlite3, "connect", side_effect=AssertionError("No accounts")):
            import jax
            import jax.numpy as jp
            from jax._src import xla_bridge
            # CPU selection alone still discovers CUDA plugins in JAX 0.8.
            self.enterContext(patch.object(xla_bridge, "discover_pjrt_plugins", return_value=None))
            spec = importlib.util.spec_from_file_location("_contact_task_cpu_learner", ROOT/"src/boulder_v1/gpu_learning.py")
            g = importlib.util.module_from_spec(spec)
            with patch.dict(sys.modules, {spec.name: g}):
                spec.loader.exec_module(g)
                self.assertEqual({device.platform for device in jax.devices()}, {"cpu"})
                cfg = g.PPOConfig(**w._ppo_profile(9))
                learner = g.init_learner(636, seed=7, config=cfg)
                self.assertEqual(learner.params["hidden"][0]["w"].shape, (636, 128))
                Carry = namedtuple("Carry", "obs reward elapsed done success failure operational_abort")
                class Env:
                    nworld, action_size, observation_size = 6, 9, 636
                    def step(self, state, action):
                        if action.shape != (self.nworld, self.action_size):
                            raise AssertionError("Only nine active actions reach fake motor intervals")
                        return state._replace(obs=state.obs.at[:, :9].add(action*.001),
                            reward=jp.ones(self.nworld), elapsed=jp.full(self.nworld, .02))
                    def reset_done(self, state):
                        return state
                env = Env()
                carrier = w._TrainingCarrier(S(jax=jax, jp=jp), env)
                self.assertIs(carrier.env, env)
                self.assertEqual(carrier.observation_size, 636)
                self.assertEqual(carrier.action_size, 26)
                state = Carry(jp.zeros((6, 636)), jp.zeros(6), jp.zeros(6), jp.zeros(6, bool),
                    jp.zeros(6, bool), jp.zeros(6, jp.int32), jp.zeros(6, bool))
                before = [np.asarray(value).copy() for value in jax.tree.leaves(learner)]
                state, collected, rollout = g.collect_rollout(carrier, state, learner, 64, cfg)
                jax.block_until_ready(rollout)
                self.assertEqual(rollout.obs.shape, (64, 6, 636))
                self.assertEqual(rollout.latent.shape, (64, 6, 26))
                np.testing.assert_allclose(rollout.duration, .2, rtol=1e-6)
                np.testing.assert_allclose(rollout.reward, 10.)
                self.assertTrue(all(np.isfinite(value).all() for value in jax.tree.leaves(rollout)))
                self.assertTrue(all(int(getattr(collected, key)) == 0 for key in
                    ("step", "bc_attempts", "bc_accepted", "bc_samples")))
                for old, current in zip(before, jax.tree.leaves(learner)):
                    np.testing.assert_array_equal(old, current)


if __name__ == "__main__":
    unittest.main()
