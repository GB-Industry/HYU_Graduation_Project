"""Lazy H8/636 task worker, called only after the host's ownership/fence proof.

No account is constructed here. Source qualification and network compatibility
are separate: a reusable network family is not permission to run a new task.
"""
from copy import deepcopy
from functools import cache, partial
import hashlib
import importlib
from importlib import metadata
import json
from pathlib import Path
import stat
import sys
import time
from types import ModuleType, SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ABI = "contact_task_motor_v1"
OBSERVATION = "contact_task_observation_v1"
FAMILY = "contact_task_policy_v1"
OBSERVATION_SIZE = 636
HORIZON, INNER_DT, PHYSICS_DT, POLICY_DT = 12., .02, .002, .2
STEPS, POLICY_PERIOD = 600, 10
GEOMETRY = ("actor_bounds_min_world_m", "actor_bounds_max_world_m", "landmarks_world_m")
FIELDS = ("qpos", "qvel", "ctrl", "eq_active")
AUTHORITIES = {"macro2-task-driven-support-v1": "scripts.contact_task_worker",
    "macro2-autonomous-task-support-v2": "scripts.autonomous_contact_task_worker",
    "macro2-stable-contact-support-v3": "scripts.stable_contact_task_worker",
    "macro2-research-mode-v1": "scripts.contact_task_worker",
    "macro2-research-mode-v2": "scripts.contact_task_worker"}
REQUIREMENTS = ("pyproject.toml", "requirements.txt", "requirements-gpu.in", "requirements-gpu.lock",
    "requirements-ppo.in", "requirements-ppo.lock")
CONTACT_POLICY = dict(schema="contact_task_contact_policy_v1", native_support_force_tolerance_N=1e-6,
    native_unexpected_contact_resultant_cutoff_N=1e-6, native_friction_tolerance_N=1e-6,
    task_native_loaded_contact_cutoff_N=1e-6,
    gpu_loaded_contact_cutoff_N=1e-4, gpu_friction_tolerance_N=1e-4,
    native_gpu_cutoffs_identical=False, native_gpu_conformance_claimed=False)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read(path):
    return json.loads(Path(path).read_text())


def _write(path, value):
    with Path(path).open("x") as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False)+"\n")


def _phase(budget, name):
    hook = getattr(getattr(budget, "supervisor", None), "phase", None)
    if hook is not None:
        hook(budget.job, name)


def _request_guard(c):
    if c.get("perturb", False) is not False:
        raise ValueError("Contact-task perturbation is not implemented; reject before backend/auth execution")
    if c.get("phase") == "qualified_randomization":
        raise NotImplementedError("qualified_randomization is not implemented; only fixed registered layouts are supported")
    if c.get("operation") == "train" and any(c.get(key) is not None for key in ("prior_job", "prior_checkpoint")):
        raise ValueError("Training resumes an exact checkpoint_job/checkpoint; prior_job is a frozen evaluation comparator, never silently ignored")


def _categories(tasks):
    return sorted({(task["operation"], task["moving_limb"]) for task in tasks})


def _own_jobs(supervisor):
    status = supervisor.status()
    if status.get("halt_reason") or any(job["state"] == "uncertain" for job in status["jobs"]):
        raise RuntimeError("Contact-task account stopped/uncertain; no policy admission")
    return status["jobs"]


def _research_authority(supervisor):
    return ((getattr(supervisor, "authorization_id", None), getattr(supervisor, "rules", {}).get("schema")) in
        (("macro2-research-mode-v1", "research_local_v1"), ("macro2-research-mode-v2", "research_local_v2"))
        and getattr(supervisor, "worker_module", None) == "scripts.contact_task_worker")


@cache
def _pure():
    # Never execute boulder_v1.__init__ for pre-device contract validation.
    name = "_contact_task_worker_contract"
    package = ModuleType(name)
    package.__path__ = [str(ROOT / "src/boulder_v1")]
    sys.modules[name] = package
    modules = [importlib.import_module(name+"."+part) for part in
        ("contact_task", "contact_task_layout", "contact_task_control", "contact_task_edge", "contact_task_brake")]
    # This PRIVATE copy runs the factory's complete provenance preflight with
    # inert owners. Actual construction later uses the untouched real factory.
    def model(xml):
        tree = ET.fromstring(xml)
        actor = tree.find("./worldbody/body[@name='climber_root']")
        masses = [float(body.find("inertial").get("mass")) if body.find("inertial") is not None
            else sum(float(geom.get("mass")) for geom in body.findall("geom")) for body in actor.iter("body")]
        gravity = np.fromstring(tree.find("option").get("gravity", "0 0 -9.81"), sep=" ")
        return SimpleNamespace(body_subtreemass=np.asarray([sum(masses)]),
            body=lambda name: SimpleNamespace(id=0), opt=SimpleNamespace(gravity=gravity))
    modules[1]._backend = lambda: SimpleNamespace(model=model, data=lambda model: None)
    return SimpleNamespace(task=modules[0], layout=modules[1], control=modules[2], edge=modules[3], brake=modules[4])


def _device():
    import jax
    import jax.numpy as jp
    from boulder_v1 import gpu_learning as g
    from boulder_v1.gpu_contact_task_env import GpuContactTaskEnv
    from boulder_v1.contact_task_edge import make_fixture as edge_fixture
    return SimpleNamespace(jax=jax, jp=jp, g=g, Env=GpuContactTaskEnv, edge_fixture=edge_fixture)


def _producer(supervisor, identity, modes, names=()):
    from scripts.stage1_campaign import HardViolation, checked, read_json

    if not isinstance(identity, str) or not identity:
        raise ValueError("An explicit same-account producer is required")
    job = supervisor.get(identity)
    directory = Path(job["output"])
    if job["id"] != identity or job["state"] != "succeeded" or job["config"]["mode"] not in modes:
        raise ValueError("Require a succeeded sealed same-account producer")
    if directory != Path(supervisor.directory)/identity or directory != directory.resolve():
        raise HardViolation("Aliased or cross-account producer output")
    checked(directory, directory=True)
    details = job.get("details", {})
    if any(owner.get(key) for owner in (job, details) for key in ("hard_limit", "watchdog_stop", "resource_violation", "hard_stop")):
        raise HardViolation("A hard-stopped producer cannot supply sealed inputs")
    sources = job.get("sources")
    if not isinstance(sources, dict) or not sources:
        raise HardViolation("Producer captured source inventory is missing")
    fingerprint = hashlib.sha256(json.dumps(dict(config=job["config"], sources=sources), sort_keys=True).encode()).hexdigest()
    if job.get("fingerprint") != fingerprint:
        raise HardViolation("Producer source/config fingerprint mismatch")
    # integrity(job) is a LIVE output guard, not a sealed-parent validator. In
    # particular, the launcher legitimately adds supervisor.json after sealing.
    required = tuple(dict.fromkeys((*names, "source.zip", "sourcezip.json", "result.json")))
    for name in required:
        path = directory/name
        if (Path(name).is_absolute() or str(Path(name)) != name or ".." in Path(name).parts
                or path != path.resolve() or not path.is_relative_to(directory)):
            raise HardViolation("Noncanonical producer artifact: "+name)
        digest = details.get("files", {}).get(name)
        if not isinstance(digest, str) or len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise HardViolation("Missing or unsealed producer artifact: "+name)
        try:
            info = checked(path)
            actual = _sha(path)
            after = checked(path)
        except OSError as exc:
            raise HardViolation("Producer artifact unavailable: "+name) from exc
        fields = ("st_dev", "st_ino", "st_mode", "st_nlink", "st_size", "st_mtime_ns", "st_ctime_ns")
        if actual != digest or any(getattr(info, field) != getattr(after, field) for field in fields):
            raise HardViolation("Changed producer artifact or file identity: "+name)
    try:
        archive = read_json(directory/"sourcezip.json")
        result = read_json(directory/"result.json")
    except (OSError, ValueError, TypeError) as exc:
        raise HardViolation("Invalid sealed producer source/result JSON receipt") from exc
    if (not isinstance(archive, dict) or archive.get("schema") != "long_stage2_sourcezip_v1" or archive.get("sources") != sources
            or archive.get("sha256") != details["files"]["source.zip"]):
        raise HardViolation("Producer captured source archive/manifest binding mismatch")
    if (not isinstance(result, dict) or result.get("schema") != "stage1_result_v1" or result.get("complete") is not True
            or "actual_resources" not in result
            or "actual_resources" in details and result["actual_resources"] != details["actual_resources"]):
        raise HardViolation("Producer success result is not the sealed complete receipt")
    actual = result["actual_resources"]
    counters = {"episodes", "evaluation", "teacher", "policy_decisions", "native_intervals", "optimizer_updates"}
    if (not isinstance(actual, dict) or set(actual) != counters or any(type(value) is not int or value < 0 for value in actual.values())
            or "quota" in job and any(actual[key] > job["quota"][key] for key in counters)):
        raise HardViolation("Producer result resource receipt is invalid")
    return job


def _bank_identity(bank, c):
    api = _pure()
    (api.edge if "edge_probe" in bank else api.layout).make_fixture(bank)
    if (bank["fixture"] != c.get("fixture", api.layout.FIXTURE)
            or bank["layout"]["id"] != c.get("layout_id", "movement_anchor")
            or c.get("layout_seed") is not None or not bank["starts"]):
        raise ValueError("Exact contact-task bank/layout/seed mismatch")
    tree = ET.fromstring(bank["fixture_metadata"]["mjcf_xml"])
    if (tree.tag != "mujoco" or tree.find("option").get("timestep") != "0.002"
            or len(tree.findall(".//actuator/*")) != 25):
        raise ValueError("Require original motor physics and 25 actuators")
    return dict(nq=32, nv=31, nu=25, neq=len(tree.findall("./equality/*")))


def load_bank(c, supervisor, *, validated=False):
    job = _producer(supervisor, c.get("bank_job"), ("pose_opt", "gpu_validate"))
    is_validation = job["config"].get("operation") == "validate" and job["config"]["mode"] == "gpu_validate"
    is_edge_validation = job["config"].get("operation") == "edge_gpu" and job["config"]["mode"] == "gpu_validate"
    if (validated and not is_validation or not (is_validation or is_edge_validation)
            and (job["config"]["mode"] != "pose_opt" or job["config"].get("operation") not in ("author", "edge_author"))):
        raise ValueError("Require sealed contact-task author/validation producer, not an old bank")
    name = "validated-bank.json" if is_validation or is_edge_validation else "bank.json"
    _producer(supervisor, job["id"], (job["config"]["mode"],), (name,))
    bank = _read(Path(job["output"])/name)
    if "research_scope" in bank:
        from scripts.research_campaign import authenticate_nominal
        authenticate_nominal(c, bank, job, supervisor)
    elif c.get("phase") == "research_nominal" or job["config"].get("phase") == "research_nominal":
        raise ValueError("research_nominal requires its authenticated restricted bank")
    _bank_identity(bank, c)
    if ("edge_probe" in bank) != (job["config"].get("operation") in ("edge_author", "edge_gpu")):
        raise ValueError("Edge/reference producer scope mismatch")
    return bank


def _physical_sources():
    sources = ("scripts/contact_task_worker.py", "scripts/contact_task_native.py",
        "src/boulder_v1/contact_task.py", "src/boulder_v1/contact_task_layout.py",
        "src/boulder_v1/contact_task_control.py", "src/boulder_v1/contact_task_posture.py",
        "src/boulder_v1/contact_task_brake.py",
        "src/boulder_v1/contact_task_edge.py", "src/boulder_v1/gpu_contact_task_env.py",
        "src/boulder_v1/gpu_env.py", "src/boulder_v1/gpu_support.py", "src/boulder_v1/gpu_model.py",
        "src/boulder_v1/gpu_learning.py", "src/boulder_v1/contact_geometry.py", "src/boulder_v1/static_state.py",
        "src/boulder_v1/static_control.py", "src/boulder_v1/weight_shift_posture.py",
        "scripts/autonomous_contact_task_worker.py", "scripts/stage2_native.py",
        "src/boulder_v1/grasp.py", "src/boulder_v1/support.py", "src/boulder_v1/runtime.py",
        "src/boulder_v1/motor_skill.py", "src/boulder_v1/reference_control.py",
        "src/boulder_v1/support_allocation.py", "src/boulder_v1/fatigue.py",
        "src/boulder_v1/contact.py", "src/boulder_v1/execution.py") + REQUIREMENTS
    return {name: _sha(ROOT/name) for name in sources}


def _backend_contract():
    # Distribution metadata is portable text; never import an engine to query it.
    versions = {}
    for name in ("numpy", "scipy", "mujoco", "mujoco-mjx", "mujoco-warp", "warp-lang",
            "jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt", "optax"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return dict(schema="contact_task_backend_versions_v1", installed_versions=versions,
        requirements_sha256={name: _sha(ROOT/name) for name in REQUIREMENTS})


def _physical_signature(bank):
    # Native and GPU use different interpreters. Pin shared source/locks here;
    # installed package versions belong to the NN execution contract instead.
    # Bind restricted Native receipts without changing the reusable NN contract.
    scope = dict(scope_digest=_digest(bank["research_scope"]),
        research_source_sha256=_sha(ROOT/"scripts/research_campaign.py")) if "research_scope" in bank else {}
    return _digest(dict(model_xml_sha256=bank["model_xml_sha256"], profile=bank["physical_parameters"],
        controller=bank["controller"], edge_probe=bank.get("edge_probe"),
        clocks=[HORIZON, INNER_DT, PHYSICS_DT, POLICY_DT], contact_policy=CONTACT_POLICY,
        sources=_physical_sources(), **scope))


def _spec(c, bank):
    api = _pure().task
    raw = c.get("task_list")
    if type(raw) is not list or len(raw) not in (1, c["nworld"]):
        raise ValueError("Require one normalized task or exactly one per world")
    tasks, ids = [], []
    metadata = bank["fixture_metadata"]
    for task in raw:
        bound = api.bind_task(task, metadata["scene"])
        if bound["source_contacts"] != metadata["scene"]["start_configuration"]:
            raise ValueError("Task must use this bank's actual four source contacts")
        for key, expected in (("model_sha256", bank["model_xml_sha256"]),
                ("profile_sha256", metadata["profile_sha256"])):
            if bound["context"].get(key, expected) != expected:
                raise ValueError("Task physical context mismatch")
        if bound["operation"] == "rest" and bound["root_region"] is not None:
            rules = _pure().layout.contract()
            definition = next(row for row in rules["layouts"] if row["id"] == bank["layout"]["id"])
            declared = deepcopy(next(row["root_region"] for row in rules["tasks"] if row["id"] == "A_rest"))
            declared["center_m3"][2] += definition["root_height_shift_m"]
            nominal = _pure().layout._foundation()[0]["fixture_metadata"]["seed_qpos"][:3]
            nominal = [nominal[0], nominal[1], nominal[2]+definition["root_height_shift_m"]]
            if (bound["root_region"] != declared or declared["center_m3"] != nominal
                    or metadata["seed_qpos"][:3] != nominal
                    or declared["half_size_m3"] != [.05, .06, .012]):
                raise ValueError("Rest acquisition region must be the pinned layout nominal-root region, not a per-start goal")
        ids.append(bound.pop("task_id"))
        # Config and producer rows retain exactly the pure normalized task, so
        # display and digest consumers see the same task even without context.
        tasks.append(api.validate_task(task))
    catalog = list({key: value for key, value in zip(ids, tasks)}.values())
    signature = _physical_signature(bank)
    if bank.get("physical_signature_sha256", signature) != signature:
        raise ValueError("Bank physical signature changed")
    spec = dict(schema="contact_task_qualification_v1", seed=c["seed"], controller=c["controller"],
        task_ids=sorted(set(ids)), tasks=catalog, layout_geometry_id=bank["layout"]["geometry_id"],
        physical_signature_sha256=signature, model_xml_sha256=bank["model_xml_sha256"],
        source_sha256=_digest({key: bank[key] for key in
            ("layout", "fixture_metadata", "physical_parameters", "controller", "starts")}),
        start_ids=[s["id"] for s in bank["starts"]])
    if "research_scope" in bank:
        spec.update(scope_digest=_digest(bank["research_scope"]), research_scope=deepcopy(bank["research_scope"]))
    return tasks, spec


def _quota_room(budget, amount, counter="policy_decisions"):
    budget.check()
    if budget.actual[counter]+amount > budget.job["quota"][counter]:
        raise ValueError("Requested execution cannot fit frozen quota: "+counter)


def _headroom(budget, reserve=360.):
    budget.check()
    elapsed = time.clock_gettime(time.CLOCK_BOOTTIME)-budget._started_clock
    return budget.job["runtime_cap_s"]-elapsed > reserve


def _preflight(c, bank, budget, research=False):
    _request_guard(c)
    _pure().brake.action_contract(c["controller"])
    tasks, spec = _spec(c, bank)
    operation = c["operation"]
    if "edge_probe" in bank:
        raise ValueError("Edge-only banks cannot qualify tasks or train/evaluate an NN; use edge_gpu")
    scoped = "research_scope" in bank
    if scoped:
        if (research is not True or c.get("phase") != "research_nominal"
                or not _research_authority(getattr(budget, "supervisor", None))
                or _digest(bank) != _digest(load_bank(c, budget.supervisor))):
            raise ValueError("Require authenticated Research nominal scope")
    elif c.get("phase") == "research_nominal" or len(bank["starts"]) != 3 or {s["family"] for s in bank["starts"]} != {"nominal", "offset", "heldout"}:
        raise ValueError("Require all three requested authored source starts; incomplete banks are not filtered into qualification")
    if c["controller"] == "motor_rates" and operation in ("validate", "evaluate"):
        raise NotImplementedError("Independent 26-motor positive comparator is not implemented; no fabricated positive")
    if operation == "train":
        definition = next(row for row in _pure().layout.contract()["layouts"] if row["id"] == bank["layout"]["id"])
        phase = c.get("phase", "anchor")
        if scoped:
            phase = "anchor"
        if bank["layout"]["partition"] != "train" or phase not in ("anchor", "layout_family"):
            raise ValueError("Training requires a registered train partition and anchor/layout_family phase; validation/test never train")
        initial = {"movement_anchor": ("B_hand", set(_pure().task.LIMBS[:2])),
            "asymmetric": ("C_foot", set(_pure().task.LIMBS[2:]))}
        if phase == "anchor" and bank["layout"]["id"] not in initial:
            raise ValueError("Initial hand category uses movement_anchor; initial foot category uses asymmetric, not another layout")
        for task in tasks:
            if task["operation"] not in ("rest", "prepare", "unload", "release", "transfer"):
                raise ValueError("This training category does not implement recovery")
            if task["moving_limb"] is None:
                if "A_rest" not in definition["task_groups"]:
                    raise ValueError("Rest is not registered on this layout")
                continue
            if phase == "anchor":
                group, limbs = initial[bank["layout"]["id"]]
                allowed = group in definition["task_groups"] and task["moving_limb"] in limbs
            else:
                allowed = any(family["id"] in definition["task_groups"]
                    and task["moving_limb"] in family.get("moving_limbs", []) for family in _pure().layout.contract()["tasks"])
            if not allowed:
                raise ValueError("Requested limb category is not registered for this layout/initial category")
        if (c["updates"] < 1 or c["horizon"] not in ((16, 32, 64) if research else (64,)) or c.get("policy_lr", .0002) != .0002
                or not any(s["split"] == "train" for s in bank["starts"])):
            raise ValueError("Teacher-free PPO requires train sources, H64 (Research H16/32/64), positive cycles and LR=.0002")
        return tasks, spec, [tasks]
    if scoped and c["nworld"] != 6:
        raise ValueError("Restricted qualification/evaluation requires six repeats of the one nominal start")
    if c["nworld"] not in (6, 8) or 2*len(bank["starts"]) > c["nworld"] or c["decisions"] < STEPS:
        raise ValueError("Qualification/evaluation needs 6/8 worlds, indexed source pairs covering every start and >=600 inner steps")
    catalog = spec["tasks"]
    limit = 4 if operation == "validate" else 2
    if len(catalog) > limit:
        raise ValueError(f"Full-source task coverage exceeds {limit} unique tasks for {operation}")
    arms = 2 if operation == "validate" else 4 if c.get("prior_job") is not None else 3
    passes = arms*len(catalog)
    if passes > (32 if operation == "validate" else 8):
        raise ValueError("Task catalog exceeds frozen arm/batch pass bound")
    # Source construction scans native intervals, not env.step/policy decisions.
    # Its actual interval count is retained separately in the preparation report.
    _quota_room(budget, c["nworld"]*passes*STEPS)
    return tasks, spec, [[task] for task in catalog]


def _ppo_profile(active):
    return dict(mode="scratch", learning_rate=.0002, initial_std=.5, clip_ratio=.2,
        value_coefficient=.5, entropy_coefficient=.005, max_grad_norm=.5, max_kl=.02,
        gamma=.999, gae_lambda=.995, discount_dt=.02, residual_scale=.1, epochs=2,
        minibatches=2, actor_mean_bound=2., active_actions=active)


def binding(env):
    abi, active = _pure().brake.action_contract(env.controller)
    if (env.observation_size != OBSERVATION_SIZE or env.active_actions != active or env.action_size != active
            or len(env.holds) != 8 or env.contracts["abi"] != abi
            or env.contracts["observation_version"] != OBSERVATION
            or env.contracts["model_abi"] != _bank_identity(env.bank, dict(layout_id=env.bank["layout"]["id"]))
            or env.identity["model_xml_sha256"] != env.bank["model_xml_sha256"]
            or env.decision_dt != INNER_DT or env.dt != PHYSICS_DT or env.horizon_s != HORIZON):
        raise ValueError("Require exact original-physics H8/636 contact-task ABI")
    if env.controller == _pure().brake.MODE and env.contracts["controller"] != _pure().brake.controller_contract(env.contracts["controller"]):
        raise ValueError("Require explicit brake controller descriptor, not shape-only compatibility")
    return dict(model_abi=dict(family=FAMILY, **env.contracts["model_abi"]),
        observation=deepcopy(env.contracts["observation"]),
        action=dict(id=abi, interface=env.controller, size=26, active_actions=active,
            environment_size=active, inactive_carrier="exact_zero"), profile="baseline",
        environment=dict(controller=deepcopy(env.contracts["controller"]),
            reward_spec=deepcopy(env.contracts["reward_spec"]),
            physical_profile=deepcopy(env.bank["physical_parameters"]),
            network_contract=deepcopy(env.contracts["network_contract"]),
            backend_contract=_backend_contract(), contact_policy=deepcopy(CONTACT_POLICY),
            layout_registry_sha256=_sha(_pure().layout.CONTRACT),
            horizon_s=HORIZON, inner_period_s=INNER_DT, physics_timestep_s=PHYSICS_DT, policy_period_s=POLICY_DT))


def _checkpoint(c, supervisor, contract=None):
    abi, active = _pure().brake.action_contract(c["controller"])
    identity, name = c.get("checkpoint_job"), c.get("checkpoint")
    if identity is None and name is None:
        return None
    if not isinstance(name, str) or Path(name).name != name or name in ("", ".", ".."):
        raise ValueError("Require a bounded checkpoint name")
    if (getattr(supervisor, "authorization_id", None) == "macro2-research-mode-v2"
            and supervisor.get(identity)["config"].get("operation") == "initialize_brake"):
        from scripts.research_import import initialized_brake_checkpoint
        return initialized_brake_checkpoint(c, supervisor, contract, purpose=c.get("operation", "evaluate"))
    if (getattr(supervisor, "authorization_id", None) == "macro2-research-mode-v2"
            and supervisor.get(identity)["config"].get("operation") == "import_checkpoint"):
        from scripts.research_import import imported_checkpoint
        return imported_checkpoint(c, supervisor, contract, purpose=c.get("operation", "evaluate"))
    job = _producer(supervisor, identity, ("gpu_train",), (name+"/manifest.json", name+"/state.npz"))
    path = Path(job["output"])/name
    manifest = _read(path/"manifest.json")
    contracts = manifest.get("contracts", {})
    action = contracts.get("action", {})
    model, environment = contracts.get("model_abi", {}), contracts.get("environment", {})
    if (job["config"].get("operation") != "train" or manifest.get("schema") != "boulder_gpu_learner_v1"
            or manifest.get("state_sha256") != _sha(path/"state.npz")
            or contracts.get("model_abi", {}).get("family") != FAMILY
            or contracts.get("observation", {}).get("id") != OBSERVATION
            or contracts.get("observation", {}).get("size") != OBSERVATION_SIZE
            or contracts.get("observation", {}).get("hold_slots") != 8 or contracts.get("profile") != "baseline"
            or any(model.get(key) != value for key, value in (("nq", 32), ("nv", 31), ("nu", 25), ("neq", 8)))
            or environment.get("layout_registry_sha256") != _sha(_pure().layout.CONTRACT)
            or environment.get("backend_contract") != _backend_contract()
            or environment.get("contact_policy") != CONTACT_POLICY
            or any(environment.get(key) != value for key, value in (("horizon_s", HORIZON),
                ("inner_period_s", INNER_DT), ("physics_timestep_s", PHYSICS_DT), ("policy_period_s", POLICY_DT)))
            or action.get("id") != abi or action.get("size") != 26
            or action.get("interface") != c["controller"] or action.get("active_actions") != active
            or action.get("environment_size") != active or action.get("inactive_carrier") != "exact_zero"
            or c["controller"] == _pure().brake.MODE and environment.get("controller") != _pure().brake.controller_contract(environment.get("controller", {}))
            or manifest.get("config") != _ppo_profile(active)
            or manifest.get("curriculum", {}).get("teacher_free") is not True
            or contract is not None and contracts != contract):
        raise ValueError("Require exact teacher-free 636 checkpoint; original459/628/718 and cross-ABI priors are forbidden")
    _numeric_state(path/"state.npz", manifest)
    return path, manifest


def _numeric_state(path, manifest, *, require_no_bc=True):
    """Pure NPZ inspection; no learner initialization, optimizer or device calls."""
    declared = manifest.get("arrays", {})
    names = sorted(declared)
    shapes = [entry.get("shape") for entry in declared.values()]
    if require_no_bc and (manifest.get("contracts", {}).get("observation", {}).get("size") != OBSERVATION_SIZE
            or [OBSERVATION_SIZE, 128] not in shapes or shapes.count([OBSERVATION_SIZE]) < 2):
        raise ValueError("Checkpoint numeric NN input and observation statistics must actually have width 636")
    if len(names) < 3 or names != [f"leaf_{i:04d}" for i in range(len(names))]:
        raise ValueError("Require the exact numeric learner-leaf inventory")
    with np.load(path, allow_pickle=False) as archive:
        if sorted(archive.files) != names or len(set(archive.files)) != len(names):
            raise ValueError("Checkpoint numeric inventory mismatch")
        for name in names:
            value = archive[name]
            if (value.dtype.kind not in "bifu" or not np.isfinite(value).all()
                    or declared[name] != dict(shape=list(value.shape), dtype=str(value.dtype))):
                raise ValueError("Checkpoint contains invalid/nonfinite numeric state")
        # LearnerState ends with these three scalar counters, in this exact ABI.
        if require_no_bc and any(archive[name].shape != () or archive[name].dtype.kind not in "iu"
                or int(archive[name]) != 0 for name in names[-3:]):
            raise ValueError("BC attempts/accepted/samples must all be zero")


def _prior_checkpoint(c, supervisor, bank, spec):
    identity, name = c.get("prior_job"), c.get("prior_checkpoint")
    if identity is None and name is None:
        return dict(checkpoint=None, comparison=dict(status="UNAVAILABLE", reason="No frozen prior requested", fabricated_zero=False))
    if identity is None:
        raise ValueError("Frozen prior requires an explicit same-account prior_job")
    job = _producer(supervisor, identity, ("gpu_train", "pose_opt"))
    packet_ref = packet = None
    source_identity = identity
    if job["config"]["mode"] == "pose_opt" and not (getattr(supervisor, "authorization_id", None) == "macro2-research-mode-v2"
            and job["config"].get("operation") == "import_checkpoint"):
        _producer(supervisor, identity, ("pose_opt",), ("frozen-prior.json", "frozen-prior.npz"))
        if job["config"].get("operation") != "export":
            raise ValueError("A prior packet must be a sealed contact-task export")
        directory = Path(job["output"])
        packet = _read(directory/"frozen-prior.json")
        source = packet.get("source_checkpoint", {})
        if (packet.get("schema") != "contact_task_frozen_prior_v1"
                or name is not None and source.get("checkpoint") != name
                or packet.get("state_artifact") != "frozen-prior.npz"
                or packet.get("state_sha256") != _sha(directory/"frozen-prior.npz")):
            raise ValueError("Prior packet does not bind an actual numeric checkpoint state")
        name = source.get("checkpoint")
        source_identity = source.get("job")
        packet_ref = dict(job=identity, artifact="frozen-prior.json", sha256=_sha(directory/"frozen-prior.json"))
    if not isinstance(name, str) or Path(name).name != name or name in ("", ".", ".."):
        raise ValueError("Frozen prior training source requires a bounded checkpoint name")
    imported = (getattr(supervisor, "authorization_id", None) == "macro2-research-mode-v2"
        and supervisor.get(source_identity)["config"].get("operation") == "import_checkpoint")
    if imported:
        from scripts.research_import import imported_checkpoint
        checkpoint = imported_checkpoint(c | dict(checkpoint_job=source_identity, checkpoint=name), supervisor)
        path, manifest = checkpoint
        source_job = supervisor.get(source_identity)
    else:
        source_job = _producer(supervisor, source_identity, ("gpu_train",), (name+"/manifest.json", name+"/state.npz"))
        path = Path(source_job["output"])/name
        manifest = _read(path/"manifest.json")
    width = manifest.get("contracts", {}).get("observation", {}).get("size")
    if (manifest.get("schema") != "boulder_gpu_learner_v1" or source_job["config"].get("operation") != ("import_checkpoint" if imported else "train")
            or manifest.get("state_sha256") != _sha(path/"state.npz")):
        raise ValueError("Prior checkpoint source/schema/state receipt mismatch")
    if packet is not None and (packet.get("observation") != manifest["contracts"]["observation"]
            or packet.get("contracts") != manifest["contracts"] or packet.get("source_manifest") != manifest
            or packet["state_sha256"] != manifest["state_sha256"]
            or packet["source_checkpoint"].get("manifest_sha256") != _sha(path/"manifest.json")
            or packet.get("stats_adaptation") is not False or packet.get("optimizer_updates") != 0
            or packet.get("BC_attempts") != 0):
        raise ValueError("Frozen prior packet differs from its authenticated source/config/state")
    if width in (459, 718):
        _numeric_state(path/"state.npz", manifest, require_no_bc=False)
        if not any(row.get("shape") == [width, 128] for row in manifest["arrays"].values()):
            raise ValueError("Claimed old prior width does not describe its numeric NN")
        return dict(checkpoint=None, comparison=dict(status="UNAVAILABLE", fabricated_zero=False,
            requested_job=identity, observation_size=width, state_sha256=manifest["state_sha256"],
            reason="Authenticated old prior is cross-ABI; no 459/718 policy can consume the 636 task state"))
    if not imported:
        checkpoint = _checkpoint(c | dict(checkpoint_job=source_identity, checkpoint=name), supervisor)
    contract = manifest["contracts"]
    if contract["environment"]["physical_profile"] != bank["physical_parameters"]:
        raise ValueError("Frozen prior physical profile differs from this bank")
    keys = ("controller", "layout_geometry_id", "physical_signature_sha256", "model_xml_sha256", "source_sha256", "start_ids")
    history = manifest["curriculum"]
    if not imported and not any(all(entry.get("binding", {}).get(key) == spec[key] for key in keys)
            and set(spec["task_ids"]) <= set(entry["binding"].get("task_ids", []))
            for entry in history.get("qualification_history", [])):
        raise ValueError("Frozen prior lacks this permitted bank/task/physical-signature qualification")
    if bank["layout"]["partition"] != "train" and spec["layout_geometry_id"] in history.get("trained_geometry_ids", []):
        raise ValueError("Frozen prior was exposed to this heldout layout")
    if packet is not None and packet.get("physical_signature_sha256") != spec["physical_signature_sha256"]:
        raise ValueError("Frozen prior packet differs from its authenticated source")
    if imported:
        _admission(c, bank, supervisor, spec)
    return dict(checkpoint=checkpoint, packet_ref=packet_ref, comparison=dict(status="AVAILABLE", fabricated_zero=False,
        source_checkpoint=dict(job=source_identity, checkpoint=name), state_sha256=manifest["state_sha256"],
        **({"import_provenance_sha256": _sha(Path(source_job["output"])/"provenance.json")} if imported else {})))


def _prior_packet(c, budget, output, checkpoint, spec):
    path, manifest = checkpoint
    budget.check()
    with (path/"state.npz").open("rb") as source, (output/"frozen-prior.npz").open("xb") as target:
        while block := source.read(1024*1024):
            budget.check()
            target.write(block)
    if _sha(output/"frozen-prior.npz") != manifest["state_sha256"]:
        raise ValueError("Frozen prior copy changed authenticated numeric state")
    packet = dict(schema="contact_task_frozen_prior_v1", state_artifact="frozen-prior.npz",
        state_sha256=manifest["state_sha256"], observation=manifest["contracts"]["observation"],
        contracts=manifest["contracts"], source_manifest=manifest, physical_signature_sha256=spec["physical_signature_sha256"],
        source_checkpoint=dict(job=c["prior_job"], checkpoint=c["prior_checkpoint"], manifest_sha256=_sha(path/"manifest.json")),
        qualification_binding=spec, stats_adaptation=False, optimizer_updates=0, BC_attempts=0)
    _write(output/"frozen-prior.json", packet)
    return dict(job=budget.job["id"], artifact="frozen-prior.json", sha256=_sha(output/"frozen-prior.json"))


def export_prior(c, budget, output, supervisor):
    """POSE_OPT packet export for the video verifier; no backend or learning."""
    budget.check()
    _request_guard(c)
    if c.get("operation") != "export" or c.get("mode") != "pose_opt":
        raise ValueError("Prior packet export requires an explicit POSE_OPT export operation")
    bank = load_bank(c, supervisor, validated=True)
    _, spec = _spec(c, bank)
    if "edge_probe" in bank:
        raise ValueError("Edge probes have no supported NN export")
    _admission(c, bank, supervisor, spec)
    request = c | dict(prior_job=c.get("prior_job") or c.get("checkpoint_job"),
        prior_checkpoint=c.get("prior_checkpoint") or c.get("checkpoint"))
    prior = _prior_checkpoint(request, supervisor, bank, spec)
    if prior["checkpoint"] is None:
        raise ValueError("Export requires an actual qualified teacher-free 636 prior")
    source = prior["comparison"]["source_checkpoint"]
    packet = _prior_packet(c | dict(prior_job=source["job"], prior_checkpoint=source["checkpoint"]),
        budget, output, prior["checkpoint"], spec)
    return dict(complete=True, status="FROZEN_PRIOR_EXPORTED", prior_packet=packet, training_gate=False,
        stats_adaptation=False, optimizer_updates=0, physics_steps=0, actor_calls=0)


def _admission(c, bank, supervisor, spec):
    job = _producer(supervisor, c["bank_job"], ("gpu_validate",), ("validated-bank.json", "qualification.json"))
    report = _read(Path(job["output"])/"qualification.json")
    if (job["config"].get("operation") != "validate" or bank.get("task_qualification") != report
            or report.get("binding") != spec or _spec(job["config"], bank)[1] != spec
            or report.get("training_gate") is not True):
        raise ValueError("Require current sealed source/task/seed/controller qualification before any device")
    rebuilt = _qualification(spec, bank, report["trials"])
    if rebuilt != report or not rebuilt["training_gate"]:
        raise ValueError("Qualification evidence does not prove every requested source/task")
    return report


def _native_admission(c, bank, spec, supervisor, budget):
    """Every current source/task needs a sealed independent Native positive proof."""
    from scripts.stage1_campaign import HardViolation
    current_sources = _physical_sources()
    if spec["physical_signature_sha256"] != _physical_signature(bank):
        raise ValueError("Native admission requires fresh GPU qualification for the current physical protocol")
    required = {(start["id"], task_id) for start in bank["starts"] for task_id in spec["task_ids"]}
    witnesses = {key: [] for key in sorted(required)}
    for listed in _own_jobs(supervisor):
        budget.check()
        nc = listed["config"]
        if (listed["state"] != "succeeded" or nc.get("mode") != "native_qual" or nc.get("operation") != "native"
                or nc.get("native_control", "positive") != "positive" or nc.get("layout_id") != bank["layout"]["id"]
                or nc.get("seed") != c["seed"] or nc.get("controller") != c["controller"]):
            continue
        # Old source epochs are historical, not current failures or successes.
        # Check before _producer: integrity() requires the current full inventory.
        archived = supervisor.get(listed["id"])
        archived_sources = archived.get("sources")
        if not isinstance(archived_sources, dict) or any(archived_sources.get(name) != digest for name, digest in current_sources.items()):
            continue
        producer = _producer(supervisor, listed["id"], ("native_qual",), ("qualification.json",))
        try:
            report = _read(Path(producer["output"])/"qualification.json")
        except (OSError, ValueError, TypeError) as exc:
            raise HardViolation("Invalid current Native qualification JSON receipt") from exc
        if not isinstance(report, dict):
            raise HardViolation("Invalid current Native qualification receipt object")
        producer_sources = producer.get("sources")
        if (report.get("physical_signature_sha256") != spec["physical_signature_sha256"]
                or not isinstance(producer_sources, dict)
                or any(producer_sources.get(name) != digest for name, digest in current_sources.items())):
            continue
        _request_guard(nc)
        source = load_bank(nc, supervisor)
        nt, ns = _spec(nc, source)
        if len(nt) != 1 or ns["source_sha256"] != spec["source_sha256"]:
            continue
        index = nc.get("candidate", 0)
        if type(index) is not int or not 0 <= index < len(source["starts"]):
            raise ValueError("Native qualification has an invalid source candidate")
        start = source["starts"][index]
        key = (start["id"], ns["task_ids"][0])
        if key not in required:
            continue
        if (report.get("task") != nt[0] or report.get("task_id") != key[1] or report.get("start_id") != key[0]
                or report.get("candidate") != index or report.get("cold_qpos") != start["qpos"]
                or report.get("geometry_id") != spec["layout_geometry_id"]
                or report.get("model_sha256") != bank["model_xml_sha256"]
                or report.get("profile_sha256") != bank["fixture_metadata"]["profile_sha256"]
                or report.get("edge_probe") is not None or report.get("control") != "positive"):
            raise ValueError("Native source/task/model/profile receipt mismatch")
        evidence, preparation = report.get("evidence", {}), report.get("source_preparation", {})
        intervals = 1250+round(HORIZON/PHYSICS_DT)
        duration = report.get("actual_task_duration_s")
        event = nt[0]["context"].get("completion_mode") == "event"
        task_steps = report.get("task_intervals")
        clock_valid = (type(duration) in (int, float) and np.isfinite(duration) and abs(duration-HORIZON) <= 1e-6
            and task_steps == round(HORIZON/PHYSICS_DT))
        if event:
            clock_valid = (type(duration) in (int, float) and np.isfinite(duration) and 0 < duration <= HORIZON
                and type(task_steps) is int and 0 < task_steps <= round(HORIZON/PHYSICS_DT)
                and abs(duration-task_steps*PHYSICS_DT) <= 1e-9
                and all(type(value) is int for value in (report.get("native_intervals"), report.get("integrated_intervals"),
                    report.get("actual_counters", {}).get("native_intervals"), report.get("source_preparation_intervals"))))
            intervals = 1250+task_steps if type(task_steps) is int else -1
        qualified = (report.get("complete") is True and report.get("status") == ("TASK_SUCCESS" if event else "HORIZON")
            and (not event or report.get("success") is True)
            and report.get("physical_valid") is True and report.get("task_success") is True
            and report.get("learned_inference") is False and report.get("policy_inference_calls") == 0
            and report.get("controller", {}).get("writes_root_data") is False
            and report.get("controller", {}).get("injects_reactions") is False
            and nc.get("horizon_s", HORIZON) == report.get("horizon_s") == HORIZON
            and clock_valid
            and report.get("native_intervals") == report.get("integrated_intervals") == intervals
            and report.get("actual_counters", {}).get("native_intervals") == intervals
            and report.get("source_preparation_intervals") == 1250
            and preparation.get("task_qualified") is True and preparation.get("task_window_s", 0.) >= .5-1e-6
            and all(evidence.get(field) is True for field in ("valid", "stable", "ready", "task_qualified"))
            and evidence.get("task_window_s", 0.) >= nt[0]["stable_window_s"]-1e-6
            and (nt[0]["operation"] not in ("prepare", "unload", "release") or all(
                evidence.get(epoch+"_target_reference_feasible") is True for epoch in ("applied", "endpoint")))
            and (nt[0]["root_region"] is None or all(evidence.get(epoch+"_root_region_inside") is True
                for epoch in ("applied", "endpoint"))))
        witnesses[key].append(dict(job=producer["id"], start_id=key[0], task_id=key[1], qualified=bool(qualified),
            qualification_sha256=producer["details"]["files"]["qualification.json"],
            native_source_proof=dict(physical_signature_sha256=spec["physical_signature_sha256"],
                sources={name: producer["sources"][name] for name in current_sources},
                **({"scope_digest": spec["scope_digest"]} if "scope_digest" in spec else {}))))
    missing = [key for key, rows in witnesses.items() if not rows or not all(row["qualified"] for row in rows)]
    if missing:
        raise ValueError("Training requires matched Native AND GPU qualification (12s horizon or explicit event) for every requested source/task; missing or failed: "+str(missing))
    return [row for rows in witnesses.values() for row in rows]


def _evaluation_evidence(c, supervisor, checkpoint, identity, budget):
    """Authenticate full-source category evidence; failed rows stay in its denominator."""
    budget.check()
    job = _producer(supervisor, identity, ("gpu_eval",), ("evaluation.json", "traces.npz", "model.xml"))
    ec = job["config"]
    policy = dict(job=c["checkpoint_job"], artifact=c["checkpoint"], sha256=checkpoint[1]["state_sha256"])
    if (ec.get("operation") != "evaluate" or ec.get("phase") != "validation" or ec.get("seed") != c["seed"]
            or ec.get("controller") != c["controller"] or ec.get("horizon_s", HORIZON) != HORIZON
            or ec.get("checkpoint_job") != policy["job"] or ec.get("checkpoint") != policy["artifact"]):
        raise ValueError("Competence requires the exact frozen source checkpoint and evaluation seed")
    _request_guard(ec)
    bank = load_bank(ec, supervisor, validated=True)
    _, spec = _spec(ec, bank)
    batches = [[task] for task in spec["tasks"]]
    if ec["nworld"] not in (6, 8) or len(bank["starts"]) != 3 or len(batches) > 2:
        raise ValueError("Competence requires complete 6/8-world full-source evaluation batches")
    _admission(ec, bank, supervisor, spec)
    directory = Path(job["output"])
    report = _read(directory/"evaluation.json")
    binding_keys = ("layout_geometry_id", "physical_signature_sha256", "model_xml_sha256")
    if (report.get("schema") != "contact_task_evaluation_v1"
            or not (report.get("complete") is True or report.get("catalog_complete") is True)
            or report.get("stats_adaptation") is not False or type(report.get("optimizer_updates")) is not int
            or report["optimizer_updates"] != 0 or report.get("frozen_checkpoint") != policy
            or report.get("contracts") != checkpoint[1]["contracts"]
            or report.get("seed") != ec["seed"] or report.get("layout_id") != bank["layout"]["id"]
            or report.get("partition") != bank["layout"]["partition"]
            or report.get("trained_geometry_ids") != checkpoint[1]["curriculum"]["trained_geometry_ids"]
            or report.get("binding") != {key: spec[key] for key in binding_keys}
            or _sha(directory/"model.xml") != bank["model_xml_sha256"]):
        raise ValueError("Competence requires complete, nonadaptive, exact-ABI frozen evaluation bindings")
    trial = report.get("catalog_trials", {}).get("ppo", {})
    rows, statuses = trial.get("metrics", []), trial.get("batch_statuses", [])
    n = ec["nworld"]
    if len(rows) != n*len(batches) or len(statuses) != len(batches):
        raise ValueError("Competence must retain every world, task batch and failure")
    counts = {}
    with np.load(directory/"traces.npz", allow_pickle=False) as archive:
        for batch, tasks in enumerate(batches):
            budget.check()
            status = statuses[batch]
            steps = status.get("actual_inner_steps")
            own = [row for row in rows if row.get("batch") == batch]
            if (status.get("complete") is not True or status.get("cooperative_headroom_stop") is not False
                    or type(steps) is not int or not 0 <= steps <= STEPS
                    or status.get("horizon_executed") is not (steps == STEPS)
                    or len(own) != n or {row.get("world") for row in own} != set(range(n))):
                raise ValueError("Competence has incomplete/duplicate/filtered episodes or clocks")
            prefix = f"batch_{batch}_ppo_"
            times, done, failure = (archive[prefix+key] for key in ("time_s", "done", "failure"))
            if (times.shape != (steps+1,) or not np.isfinite(times).all()
                    or not np.allclose(times, np.arange(steps+1)*INNER_DT, atol=1e-7, rtol=0)
                    or done.shape != (steps+1, n) or failure.shape != done.shape or done.dtype.kind not in "biu"
                    or not np.isin(done, (0, 1)).all() or failure.dtype.kind not in "iu" or np.any(failure < 0)
                    or np.any(np.diff(done.astype(int), axis=0) < 0) or np.any((failure != 0) & ~done.astype(bool))
                    or not np.all(done[-1])):
                raise ValueError("Competence trace does not contain the actual complete terminal worlds")
            task = tasks[0]
            task_id = _pure().task.bind_task(task, bank["fixture_metadata"]["scene"])["task_id"]
            category = (task["operation"], task["moving_limb"])
            for row in own:
                world = row["world"]
                signature = row.get("match_signature", {})
                state_hash = signature.get("start_state_sha256")
                terminal = int(np.flatnonzero(done[:, world])[0])
                duration = row.get("actual_duration_s")
                ticks = round(duration/PHYSICS_DT) if type(duration) in (int, float) and np.isfinite(duration) else -1
                clock = ((terminal-1)*10 < ticks <= terminal*10) if terminal else ticks == 0
                if (row.get("task") != task or row.get("task_id") != task_id or row.get("arm") != "ppo"
                        or row.get("seed") != ec["seed"] or row.get("start_id") != bank["starts"][world//2 % len(bank["starts"])]["id"]
                        or not isinstance(state_hash, str) or len(state_hash) != 64
                        or signature != dict(start_state_sha256=state_hash, contact_task_sha256=_digest(task), **report["binding"])
                        or row.get("done") is not True or row.get("failure") != int(failure[-1, world])
                        or not clock or not 0 <= ticks <= round(HORIZON/PHYSICS_DT)
                        or abs(ticks*PHYSICS_DT-duration) > 1e-6
                        or row.get("completed_horizon") is not (ticks == round(HORIZON/PHYSICS_DT))
                        or np.any(failure[terminal:, world] != failure[terminal, world])
                        or any(type(row.get(field)) is not bool for field in ("physical_valid", "task_success", "operational_abort"))):
                    raise ValueError("Competence row source/task/seed/physical signature differs from its sealed trace")
                scored = counts.setdefault(category, dict(episodes=0, successes=0))
                scored["episodes"] += 1
                scored["successes"] += int(row["physical_valid"] and row["task_success"] and row["failure"] == 0
                    and not row["operational_abort"] and row.get("source_preparation_valid") is True)
    return dict(job=identity, layout_id=bank["layout"]["id"], partition=bank["layout"]["partition"],
        geometry_id=bank["layout"]["geometry_id"], counts=counts,
        sha256=job["details"]["files"]["evaluation.json"])


def _competence_gate(c, supervisor, checkpoint, budget, *, minimum_seen=1):
    if checkpoint is None or not c.get("trace_job"):
        raise ValueError("Layout-family admission requires a checkpoint and trace_job frozen validation report")
    required = _categories([_pure().task.validate_task(task) for task in c["task_list"]])
    trained = set(checkpoint[1]["curriculum"].get("trained_geometry_ids", []))
    explicit = _evaluation_evidence(c, supervisor, checkpoint, c["trace_job"], budget)
    if (explicit["layout_id"] != "validation_support" or explicit["partition"] != "validation"
            or explicit["geometry_id"] in trained):
        raise ValueError("trace_job must prove actual distinct, untrained validation_support geometry")
    reports = [explicit]
    for listed in _own_jobs(supervisor):
        budget.check()
        ec = listed["config"]
        if (listed["id"] == explicit["job"] or listed["state"] != "succeeded" or ec.get("operation") != "evaluate"
                or ec.get("mode") != "gpu_eval" or ec.get("phase") != "validation"
                or ec.get("checkpoint_job") != c["checkpoint_job"] or ec.get("checkpoint") != c["checkpoint"]
                or ec.get("seed") != c["seed"] or ec.get("layout_id") == "test_support"):
            continue
        reports.append(_evaluation_evidence(c, supervisor, checkpoint, listed["id"], budget))
    geometries = {}
    for report in reports:
        if report["partition"] == "train" and report["geometry_id"] in trained or report["geometry_id"] == explicit["geometry_id"]:
            group = geometries.setdefault(report["geometry_id"], dict(layout_id=report["layout_id"], counts={}, reports=[]))
            group["reports"].append(dict(job=report["job"], sha256=report["sha256"]))
            for category, values in report["counts"].items():
                total = group["counts"].setdefault(category, dict(episodes=0, successes=0))
                for field in total:
                    total[field] += values[field]
    qualified = {}
    for geometry, group in geometries.items():
        rows = [dict(operation=op, moving_limb=limb, **group["counts"].get((op, limb), dict(episodes=0, successes=0)))
            for op, limb in required]
        if all(row["episodes"] >= 6 and row["successes"]/row["episodes"] >= .8 for row in rows):
            qualified[geometry] = dict(layout_id=group["layout_id"], categories=rows, reports=group["reports"])
    seen = sorted(set(qualified) & trained)
    if explicit["geometry_id"] not in qualified or len(seen) < minimum_seen:
        raise ValueError("Require >=6 complete rows and >=.8 physical task success per requested operation/limb on validation_support and "+str(minimum_seen)+" seen trained geometries; failures remain in denominators")
    return dict(categories=[dict(operation=op, moving_limb=limb) for op, limb in required],
        validation_geometry_id=explicit["geometry_id"], seen_geometry_ids=seen,
        evidence={key: qualified[key] for key in [*seen, explicit["geometry_id"]]})


def _selected(supervisor):
    path = Path(supervisor.directory)/"POLICY_SELECTED.json"
    if not path.exists() and not path.is_symlink():
        return None
    info = path.lstat()
    if path != path.resolve() or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("POLICY_SELECTED must be a canonical immutable receipt")
    selected = _read(path)
    job = _producer(supervisor, selected.get("selection_job"), ("pose_opt",), ("selection.json",))
    scope = [dict(operation=op, moving_limb=limb) for op, limb in
        _categories([_pure().task.validate_task(task) for task in job["config"].get("task_list", [])])]
    if (job["config"].get("operation") != "select" or _read(Path(job["output"])/"selection.json") != selected
            or _sha(path) != job["details"]["files"]["selection.json"]
            or selected.get("schema") != "contact_task_policy_selection_v1" or selected.get("training_ended_for_scope") is not True
            or not scope or selected.get("categories") != scope or selected.get("seed") != job["config"]["seed"]
            or selected.get("controller") != job["config"]["controller"]):
        raise ValueError("POLICY_SELECTED is not the sealed same-account scoped selection")
    policy = selected["frozen_checkpoint"]
    checkpoint = _checkpoint(dict(checkpoint_job=policy["job"], checkpoint=policy["artifact"],
        controller=selected["controller"]), supervisor)
    if (policy["sha256"] != checkpoint[1]["state_sha256"] or selected.get("contracts") != checkpoint[1]["contracts"]
            or policy["job"] != job["config"].get("checkpoint_job") or policy["artifact"] != job["config"].get("checkpoint")
            or selected.get("manifest_sha256") != _sha(checkpoint[0]/"manifest.json")):
        raise ValueError("Selected actor checkpoint/manifest/636 contract changed")
    return selected


def _policy_guard(c, bank, spec, checkpoint, supervisor):
    selected = _selected(supervisor)
    categories = _categories(spec["tasks"])
    if c["operation"] == "train" and selected is not None:
        scope = {(row["operation"], row["moving_limb"]) for row in selected["categories"]}
        if scope & set(categories):
            raise ValueError("Training ended for the write-once selected user scope")
    if bank["layout"]["partition"] == "test" or c.get("phase") == "test":
        if bank["layout"]["partition"] != "test" or selected is None or checkpoint is None:
            raise ValueError("Test requires actual test geometry, POLICY_SELECTED and its exact fixed source checkpoint")
        expected = dict(job=c["checkpoint_job"], artifact=c["checkpoint"], sha256=checkpoint[1]["state_sha256"])
        scope = {(row["operation"], row["moving_limb"]) for row in selected["categories"]}
        if (selected["frozen_checkpoint"] != expected or selected["seed"] != c["seed"]
                or not set(categories) <= scope or c["operation"] not in ("validate", "evaluate")):
            raise ValueError("Test may use only the exact selected frozen actor, seed and categories; no adaptation")
    return selected


def select(c, budget, output, supervisor):
    """Freeze a user-scoped actor, not Stage2 completeness, Stage3 or a high level."""
    budget.check()
    _request_guard(c)
    marker = Path(supervisor.directory)/"POLICY_SELECTED.json"
    if marker.exists() or marker.is_symlink():
        raise ValueError("POLICY_SELECTED is write-once")
    bank = load_bank(c, supervisor, validated=True)
    _, spec = _spec(c, bank)
    if "research_scope" in bank:
        raise ValueError("Restricted nominal curriculum cannot establish whole-family selection/test competence")
    if bank["layout"]["partition"] != "train" or "edge_probe" in bank:
        raise ValueError("Selection scope must come from qualified train geometry, never test/edge probes")
    _admission(c, bank, supervisor, spec)
    checkpoint = _checkpoint(c, supervisor)
    if checkpoint is None:
        raise ValueError("Selection requires an exact teacher-free 636 checkpoint")
    categories = _categories(spec["tasks"])
    if len({limb for _, limb in categories if limb is not None}) < 2:
        raise ValueError("Scoped selection requires competence for both requested moving limbs, not a one-limb or rest-only claim")
    competence = _competence_gate(c, supervisor, checkpoint, budget, minimum_seen=2)
    history = checkpoint[1]["curriculum"]["qualification_history"]
    for geometry in competence["seen_geometry_ids"]:
        proved = False
        for entry in history:
            if entry["binding"]["layout_geometry_id"] != geometry or "research_scope" in entry["binding"]:
                continue
            budget.check()
            producer = _producer(supervisor, entry["bank_job"], ("gpu_validate",))
            request = producer["config"] | dict(bank_job=entry["bank_job"])
            source = load_bank(request, supervisor, validated=True)
            _, binding_spec = _spec(request, source)
            qualification = _admission(request, source, supervisor, binding_spec)
            if (entry["binding"] != binding_spec or entry["qualification_sha256"] != _digest(qualification)):
                raise ValueError("Trained geometry qualification provenance changed")
            _native_admission(request, source, binding_spec, supervisor, budget)
            proved = True
            break
        if not proved:
            raise ValueError("Selection requires at least two physically qualified trained geometries, not claimed geometry IDs")
    receipt = dict(schema="contact_task_policy_selection_v1", selection_job=budget.job["id"], seed=c["seed"],
        controller=c["controller"], contracts=checkpoint[1]["contracts"], categories=competence["categories"], competence=competence,
        frozen_checkpoint=dict(job=c["checkpoint_job"], artifact=c["checkpoint"], sha256=checkpoint[1]["state_sha256"]),
        manifest_sha256=_sha(checkpoint[0]/"manifest.json"), training_ended_for_scope=True,
        selection_scope="requested_operation_limb_categories_only", stage2_complete=False, stage3_qualified=False,
        high_level_launched=False)
    from scripts.stage1_campaign import write_json
    write_json(output/"selection.json", receipt)
    budget.check()
    write_json(marker, receipt, readonly=True)
    return dict(complete=True, status="SCOPED_POLICY_SELECTED", policy_selected=receipt, stage3_qualified=False)


def _initial(b, env, seed):
    indices = (b.jp.arange(env.nworld)//2) % len(env.starts)
    keys = b.jax.vmap(lambda i: b.jax.random.fold_in(b.jax.random.PRNGKey(seed), i))(b.jp.arange(env.nworld))
    state = env._make_state(indices, keys, b.jp.zeros(env.nworld, b.jp.int32), prepared=True)
    bad = ~b.jp.asarray(env.prep_valid)[indices]
    return state._replace(done=bad, failure=b.jp.where(bad, 13, 0))


def _positive(b, env, initial):
    _pure().brake.action_contract(env.controller)
    if env.controller == "motor_rates":
        raise NotImplementedError("26-motor positive must be independently implemented")
    xp, arrays = b.jp, env.task_data
    def policy(state):
        m = state.metrics
        moving = arrays["moving_codes"]
        selected = xp.arange(4)[None] == moving[:, None]
        force = xp.maximum(xp.linalg.norm(m["applied_forces_N"], axis=-1),
            xp.linalg.norm(m["endpoint_forces_N"], axis=-1))
        endpoint = env.forward(state.data)
        sample = env.measure(endpoint, state.assigned, state.goals, state.moving)
        attached = xp.concatenate((sample.hand_active > 0, m["active_contacts"][:, 2:]), axis=-1)
        feedback = dict(commands=state.commands, cold_root_position=env._bank_qpos[state.start_index, :3],
            root_position=state.data.qpos[:, :3], reference_rate_max=xp.max(xp.abs(state.rate), axis=-1),
            selected_load_N=xp.sum(xp.where(selected, force, 0.), axis=-1),
            selected_load_ratio=xp.sum(xp.where(selected, m["force_ratios"], 0.), axis=-1),
            required_support_valid=m["applied_support_valid"] & m["endpoint_support_valid"],
            stable=env._stable(endpoint), source_window_s=m["source_window_s"],
            released=(m["separation_samples"] > 0), landed=(m["landing_samples"] > 0),
            target_distance=m["target_distance_m"],
            selected_attached=xp.any(selected & attached, axis=-1),
            target_reference_feasible=(m["target_reference_feasible"] & m["applied_target_reference_feasible"]
                & m["endpoint_target_reference_feasible"]),
            root_region_outside_distance_m=m["root_region_outside_distance_m"], reach_excess_m=m["reach_excess_m"],
            root_goal_delta_m=m["root_goal_delta_m"], root_half_size_m=m["root_half_size_m"],
            root_region_required=m["root_region_required"],
            task_window_s=m["task_window_s"], moving_limb_points=endpoint.site_xpos[:, env.effectors])
        if env.controller == _pure().brake.MODE:
            feedback["positive_brake_ready"] = m["positive_brake_ready"]
            return _pure().brake.positive_action(arrays, feedback, xp=xp)
        return _pure().control.positive_action(arrays, feedback, xp=xp)
    return policy


def evaluate(b, env, initial, policy, budget):
    """At most 600 real batched steps; freeze finished worlds, stop when all end."""
    budget.check()
    def step(state, action):
        candidate = env.step(state, action[:, :env.action_size])
        return env._select(state.done, candidate, state)
    advance = b.jax.jit(step)
    state, held, completed, last = initial, b.jp.zeros((env.nworld, 26)), 0, 0.
    saved = {}
    def snapshot(current):
        values = {name: getattr(current.data, name) for name in FIELDS}
        values.update(done=current.done, failure=current.failure)
        values.update({name: current.metrics[name] for name in GEOMETRY})
        values.update({"metric_"+name: value for name, value in current.metrics.items()})
        for name, value in values.items():
            saved.setdefault(name, []).append(np.asarray(value).copy())
    snapshot(state)
    stopped = False
    while completed < STEPS and not bool(np.all(np.asarray(state.done))):
        if not _headroom(budget, 360.+max(30., 2.5*last)):
            stopped = True
            break
        if completed % POLICY_PERIOD == 0:
            held = b.jp.asarray(policy(state))
            if held.shape != (env.nworld, 26):
                raise ValueError("Policy must return a finite 26-wide carrier")
            held = b.jp.where(state.done[:, None], 0., held)
            if not np.isfinite(np.asarray(held)).all():
                raise ValueError("Policy must return finite actions for every live world")
            if env.action_size < 26 and np.any(np.asarray(held)[:, env.action_size:] != 0):
                raise ValueError("Inactive carrier channels must be exactly zero")
        _quota_room(budget, env.nworld)
        budget.charge("policy_decisions", env.nworld)
        before = time.monotonic()
        state = advance(state, held)
        b.jax.block_until_ready(state)
        last = time.monotonic()-before
        completed += 1
        if bool(np.any(np.asarray(state.operational_abort))):
            raise RuntimeError("Operational simulation overflow; never physical qualification")
        snapshot(state)
    trace = {name: np.stack(values) for name, values in saved.items()}
    for name, value in tuple(trace.items()):
        if name.startswith("metric_") and value.dtype.kind in "fc" and not np.isfinite(value).all():
            # Preserve missing measurements literally as text, not fake zeros.
            trace[name] = value.astype(str)
    trace["time_s"] = np.arange(completed+1, dtype=np.float64)*INNER_DT
    budget.check()
    rows = env.metric_summary(state)
    if len(rows) != env.nworld:
        raise ValueError("All failed and successful world rows must be retained")
    terminal_success = all(row.get("physical_valid") is True and row.get("task_success") is True
        and row.get("failure") == 0 and not row.get("operational_abort", True) for row in rows)
    ending = ("COOPERATIVE_STOP" if stopped else "HORIZON" if completed == STEPS else
        "PHYSICAL_TERMINAL_SUCCESS" if terminal_success else "PHYSICAL_TERMINAL_FAILURE")
    status = dict(complete=True, status=ending, actual_inner_steps=completed, horizon_executed=completed == STEPS,
        cooperative_headroom_stop=stopped, policy_decisions=completed*env.nworld)
    return rows, trace, status


def _trials(b, env, c, spec, budget, policies):
    initial = _initial(b, env, c["seed"])
    initial_hashes = []
    for world in range(env.nworld):
        digest = hashlib.sha256()
        for value in b.jax.tree.leaves(initial):
            value = np.asarray(value)
            value = value[world] if value.ndim and value.shape[0] == env.nworld else value
            if value.dtype.hasobject:
                raise ValueError("Initial state hashing refuses object arrays")
            digest.update(json.dumps([str(value.dtype), list(value.shape)]).encode())
            digest.update(np.ascontiguousarray(value).tobytes())
        initial_hashes.append(digest.hexdigest())
    trials, traces = {}, {}
    policies = dict(zero=lambda state: b.jp.zeros((env.nworld, 26)), positive=_positive(b, env, initial), **policies)
    for arm, policy in policies.items():
        rows, trace, status = evaluate(b, env, initial, policy, budget)
        for world, row in enumerate(rows):
            expected_task = c["task_list"][world % len(c["task_list"])]
            if row.get("task_id") != env.task_ids[world % len(env.task_ids)] or row["start_id"] != env.starts[world//2 % len(env.starts)]["id"]:
                raise ValueError("Evaluator changed indexed task/source identity")
            row.update(world=world, arm=arm, seed=c["seed"], task=expected_task,
                source_preparation_valid=bool(env.prep_valid[world//2 % len(env.starts)]),
                both_epochs_support_valid=bool(row.get("valid_support_fraction", 0.) >= 1.-1e-5),
                match_signature=dict(start_state_sha256=initial_hashes[world], contact_task_sha256=_digest(expected_task),
                    **{key: spec[key] for key in ("layout_geometry_id", "physical_signature_sha256", "model_xml_sha256")}))
        trials[arm], traces[arm] = dict(metrics=rows, status=status), trace
        if status["cooperative_headroom_stop"]:
            break
    return trials, traces


def _qualification(spec, bank, trials):
    evidence = []
    api = _pure().task
    for start in bank["starts"]:
        for task in spec["tasks"]:
            task_id = api.bind_task(task, bank["fixture_metadata"]["scene"])["task_id"]
            pair = {arm: [row for row in trials.get(arm, {}).get("metrics", [])
                if row.get("start_id") == start["id"] and row.get("task_id") == task_id] for arm in ("zero", "positive")}
            zero, positive = pair["zero"], pair["positive"]
            matched = bool(zero and positive) and len(zero) == len(positive) and all(
                z["match_signature"] == p["match_signature"] and z["world"] == p["world"]
                and z["seed"] == p["seed"] == spec["seed"] and z["task"] == p["task"] == task
                and z["match_signature"].get("contact_task_sha256") == _digest(task)
                and all(z["match_signature"].get(key) == spec[key] for key in
                    ("layout_geometry_id", "physical_signature_sha256", "model_xml_sha256"))
                and isinstance(z["match_signature"].get("start_state_sha256"), str)
                and len(z["match_signature"]["start_state_sha256"]) == 64 for z, p in zip(zero, positive))
            if "research_scope" in spec:
                matched = matched and len(zero) == 6 and {row["world"] for row in zero} == set(range(6))
            source = bool(positive) and all(row.get("source_preparation_valid") is True for row in (*zero, *positive))
            acquired = bool(positive) and all(row.get("physical_valid") is True and row.get("task_success") is True
                and row.get("both_epochs_support_valid") is True and not row.get("operational_abort", True)
                and row.get("done") is True and row.get("failure") == 0
                and (task["operation"] not in ("prepare", "unload", "release") or all(
                    row.get(epoch+"_target_reference_feasible") is True for epoch in ("applied", "endpoint")))
                and (task["root_region"] is None or all(row.get(epoch+"_root_region_inside") is True
                    for epoch in ("applied", "endpoint")))
                and row.get("task_window_s", 0.) >= task["stable_window_s"]-1e-6 for row in positive)
            nontrivial = bool(zero) and all(row.get("task_success") is False for row in zero)
            maintenance = task["operation"] == "rest" and not nontrivial
            easy = (task["operation"] == "prepare" and task["context"].get("completion_mode") == "event"
                and bool(zero) and all(type(row.get("task_success")) is bool for row in zero) and not nontrivial)
            evidence.append(dict(start_id=start["id"], task_id=task_id, source_preparation_valid=source,
                matched=matched, positive_success=acquired, nontrivial=nontrivial,
                maintenance_only=maintenance, qualified=source and matched and acquired and (nontrivial or maintenance)))
            if task["operation"] == "prepare" and task["context"].get("completion_mode") == "event":
                evidence[-1]["easy_baseline"] = easy
    # Event prepare may be easy on a start, but never on every authored start.
    for row in evidence:
        if row.get("easy_baseline"):
            row["qualified"] = (row["source_preparation_valid"] and row["matched"] and row["positive_success"]
                and any(other["task_id"] == row["task_id"] and other["nontrivial"]
                    and other["source_preparation_valid"] and other["matched"] and other["positive_success"] for other in evidence))
    complete = all(arm in trials and trials[arm]["status"].get("complete") is True
        and not trials[arm]["status"].get("cooperative_headroom_stop", True) for arm in ("zero", "positive"))
    gate = bool(evidence) and complete and all(row["qualified"] for row in evidence)
    return dict(schema="contact_task_qualification_v1", binding=deepcopy(spec), trials=trials,
        source_evidence=evidence, training_gate=gate, physical_qualified=gate,
        status="TASK_QUALIFIED" if gate else "UNQUALIFIED", stage3_qualified=False,
        quality_scope="matched_success_only_physical_integrals_no_naturalness_score",
        **({"research_scope": spec["research_scope"], "whole_family_qualified": False} if "research_scope" in spec else {}))


class _TrainingCarrier:
    """26-wide learner carrier; one RL transition holds the actor for .2 seconds.

    The frozen training quota counts actual RL transitions (N*H), not the ten
    motor intervals within each transition. Evaluation meters those separately.
    """
    action_size = 26

    def __init__(self, b, env):
        self.env = env
        self.decision_dt = POLICY_DT
        def step(state, action):
            def interval(carry, _):
                current, reward, duration = carry
                after = env.step(current, action[:, :env.action_size])
                return (after, reward+after.reward, duration+after.elapsed), None
            (after, reward, duration), _ = b.jax.lax.scan(interval,
                (state, b.jp.zeros(env.nworld), b.jp.zeros(env.nworld)), None, length=POLICY_PERIOD)
            return after._replace(reward=reward, elapsed=duration)
        self.step = b.jax.jit(step)

    def __getattr__(self, name):
        return getattr(self.env, name)


def _load_learner(b, c, contract, checkpoint, *, supervisor=None):
    cfg = b.g.PPOConfig(**_ppo_profile(contract["action"]["active_actions"]))
    if checkpoint is None:
        return b.g.init_learner(OBSERVATION_SIZE, seed=c["seed"], config=cfg), cfg, dict(
            teacher_free=True, stage=FAMILY, qualification_history=[], trained_geometry_ids=[], jobs=[])
    if checkpoint[1]["contracts"] != contract:
        raise ValueError("Resume requires exact NN family/physics/profile/layout-registry contracts")
    imported = (supervisor is not None and getattr(supervisor, "authorization_id", None) == "macro2-research-mode-v2"
        and supervisor.get(checkpoint[0].parent.name)["config"].get("operation") == "import_checkpoint")
    brake_initializer = (supervisor is not None and getattr(supervisor, "authorization_id", None) == "macro2-research-mode-v2"
        and supervisor.get(checkpoint[0].parent.name)["config"].get("operation") == "initialize_brake")
    if brake_initializer:
        verified = _checkpoint(c | dict(checkpoint_job=checkpoint[0].parent.name, checkpoint=checkpoint[0].name), supervisor, contract)
        if verified != checkpoint:
            raise ValueError("Brake initializer changed before exact learner restore")
    if imported:
        from scripts.research_import import imported_checkpoint
        verified = imported_checkpoint(c | dict(checkpoint_job=checkpoint[0].parent.name, checkpoint=checkpoint[0].name),
            supervisor, contract, purpose=c.get("operation", "evaluate"))
        if verified != checkpoint:
            raise ValueError("Imported initializer changed before exact learner restore")
    learner, restored, manifest = b.g.load_checkpoint(checkpoint[0], expected_contracts=contract)
    if (manifest != checkpoint[1] or restored != cfg or any(int(getattr(learner, name))
            for name in learner._fields if name.startswith("bc_"))):
        raise ValueError("Only exact teacher-free resume is permitted; no BC or parameter transfer")
    history = deepcopy(manifest["curriculum"])
    if imported and c.get("operation") == "train":
        history.update(jobs=[], qualification_history=[], data_initializer=dict(
            schema="research_data_initializer_v2", import_job=checkpoint[0].parent.name,
            original_manifest=deepcopy(manifest), provenance=_read(checkpoint[0].parent/"provenance.json")))
    return learner, restored, history


def _train(b, env, c, spec, qualification, checkpoint, budget, output, contract, native_witnesses, competence):
    _phase(budget, "compile")
    learner, cfg, history = _load_learner(b, c, contract, checkpoint, supervisor=getattr(budget, "supervisor", None))
    history["qualification_history"].append(dict(bank_job=c["bank_job"], binding=spec,
        qualification_sha256=_digest(qualification), native_witnesses=deepcopy(native_witnesses),
        layout_family_admission=deepcopy(competence)))
    history["jobs"] = list(dict.fromkeys([*history["jobs"], budget.job["id"]]))
    rollout = _TrainingCarrier(b, env)
    kernels = b.g.training_kernels(rollout, c["horizon"], cfg)
    state, completed, attempted, last, reason = env.reset(), 0, 0, 0., None
    def save():
        _phase(budget, "run")
        name = f"checkpoint-{int(learner.rollouts):010d}"
        if not (output/name).exists():
            b.g.save_checkpoint(output/name, learner, config=cfg, contracts=contract,
                curriculum=history, external_cost_totals=deepcopy(budget.actual))
        return name
    with (output/"metrics.jsonl").open("x") as stream:
        for cycle in range(c["updates"]):
            if not _headroom(budget, 360.+max(60., 2.5*last)):
                break
            amount = c["nworld"]*c["horizon"]
            _quota_room(budget, amount)
            _quota_room(budget, 4, "optimizer_updates")
            budget.charge("policy_decisions", amount)
            before = time.monotonic()
            next_state, proposal, metric = b.g.train(rollout, state, updates=1, horizon=c["horizon"],
                budget=budget, learner=learner, config=cfg, kernels=kernels)
            b.jax.block_until_ready(proposal)
            if cycle == 0:
                _phase(budget, "run")
            last = time.monotonic()-before
            attempted += 1
            finite = all(np.isfinite(np.asarray(value)).all() for value in b.jax.tree.leaves((proposal, metric))
                if np.asarray(value).dtype.kind in "bifuc")
            if not finite or not bool(metric.get("proposals_finite", False)):
                reason = "Nonfinite PPO proposal; retained last valid learner"
                break
            state, learner = next_state, proposal
            completed += 1
            history["trained_geometry_ids"] = sorted(set(history["trained_geometry_ids"]) | {spec["layout_geometry_id"]})
            stream.write(json.dumps(dict(cycle=cycle, metrics={key: np.asarray(value).tolist()
                if value is not None else None for key, value in metric.items()},
                task_rows=env.metric_summary(state), physical_policy_qualification=False), allow_nan=False)+"\n")
            stream.flush()
            if completed % 16 == 0:
                save()
    return dict(complete=True, status="SCIENTIFIC_FAILURE" if reason else
        "PLANNED_CYCLES_COMPLETED" if completed == c["updates"] else "COOPERATIVE_STOP",
        reason=reason, final_checkpoint=save(), completed_updates=completed,
        scientific_training_completed=not reason and completed == c["updates"],
        RL_transitions=attempted*c["nworld"]*c["horizon"], teacher_targets=False, imitation=False,
        BC_attempts=0, physical_policy_qualification=False, stage3_qualified=False,
        contracts=contract, actual_resources=deepcopy(budget.actual),
        curriculum_scope="requested_categories_on_physically_qualified_fixed_layouts_only",
        trained_geometry_ids=history["trained_geometry_ids"], stage2_complete=False,
        **({"research_scope": spec["research_scope"]} if "research_scope" in spec else {}))


def _save_traces(output, traces):
    with (output/"traces.npz").open("xb") as stream:
        np.savez_compressed(stream, **traces)


def edge_gpu(c, budget, output, supervisor):
    """One authored shoe-roll probe, never an NN task/training qualification."""
    budget.check()
    _request_guard(c)
    if c.get("operation") != "edge_gpu" or c.get("mode") != "gpu_validate":
        raise ValueError("Edge qualification requires an explicit edge_gpu operation")
    bank = load_bank(c, supervisor)
    if bank["layout"]["partition"] == "test":
        raise NotImplementedError("Edge test probes have no fixed selected-actor adapter; no test exposure")
    if "edge_probe" not in bank or len(bank["starts"]) != 1 or bank["starts"][0]["family"] != "nominal":
        raise ValueError("edge_gpu requires the one-pose strictly authored edge bank")
    probe = bank["edge_probe"]
    if (probe["limb"] != {"LF": "LEFT_FOOT", "RF": "RIGHT_FOOT"}.get(c.get("probe_limb"))
            or probe["side"] != c.get("edge_side") or probe["roll_deg"] != c.get("edge_roll_deg")):
        raise ValueError("Edge bank and explicit limb/side/roll config differ")
    tasks, spec = _spec(c, bank)
    if (len(tasks) != 1 or tasks[0]["operation"] != "rest" or tasks[0]["root_region"] is not None
            or c["controller"] != "task_space" or c.get("updates", 0) != 0
            or any(c.get(key) is not None for key in ("checkpoint_job", "checkpoint", "prior_job", "prior_checkpoint"))):
        raise ValueError("Edge probes require one explicit support-maintenance rest task, no root goal or learned actor")
    if not 1 <= c["nworld"] <= 32 or c["decisions"] < STEPS or c.get("horizon_s", HORIZON) != HORIZON:
        raise ValueError("Edge GPU probes require bounded worlds and the full 600-step/12s horizon")
    _quota_room(budget, 2*STEPS*c["nworld"])
    if not _headroom(budget, 420.):
        return dict(complete=False, status="COOPERATIVE_STOP", edge_qualified=False, training_gate=False)
    b = _device()
    env = b.Env(nworld=c["nworld"], bank=bank, tasks=tasks, split="all", horizon_s=HORIZON,
        seed=c["seed"], controller="task_space", decimation=10, factory=partial(b.edge_fixture, bank), train_only=False)
    contract = binding(env)
    edge_contract = env.contracts["edge_qualification"]
    expected = dict(both_epochs=True, minimum_band_fraction=.70, minimum_signed_normalized_centroid=.5,
        minimum_sole_load_BW=.15, all_four_supports=True, sustained_s=.5, first_sample_elapsed_s=0.,
        yaw_criterion=False, independent_of_rest_task_success=True)
    if (any(edge_contract.get(key) != value for key, value in expected.items())
            or not np.isclose(.15*edge_contract["body_weight_N"], probe["minimum_load_N"], atol=1e-8, rtol=0)):
        raise ValueError("Require actual both-native-epoch sustained edge metrics, independent of rest success")
    _write(output/"preparation.json", dict(report=env.prep_report, contracts=env.contracts))
    with (output/"model.xml").open("x") as stream:
        stream.write(bank["fixture_metadata"]["mjcf_xml"])
    trials, traces = _trials(b, env, c, spec, budget, {})
    for trial in trials.values():
        for row in trial["metrics"]:
            names = ("edge_window_s", "edge_min_sole_load_N", "edge_fraction_min", "edge_centroid_min")
            values = [row.get(key) for key in names]
            finite = all(type(value) in (int, float) and np.isfinite(value) for value in values)
            row["edge_qualified"] = bool(finite and row.get("edge_qualified") is True
                and row.get("edge_sample_valid") is True and row["physical_valid"] is True
                and row["source_preparation_valid"] is True and row["completed_horizon"] is True
                and not row["operational_abort"] and row["failure"] in (0, 14)
                and values[0] >= .5-1e-6 and values[1] >= probe["minimum_load_N"]-1e-6
                and values[2] >= .70 and values[3] >= .5)
    complete = len(trials) == 2 and all(trial["status"]["horizon_executed"]
        and not trial["status"]["cooperative_headroom_stop"] for trial in trials.values())
    qualified = complete and all(row["edge_qualified"] for row in trials["positive"]["metrics"])
    report = dict(schema="contact_task_edge_gpu_qualification_v1", complete=complete,
        status="EDGE_QUALIFIED" if qualified else "EDGE_UNQUALIFIED", edge_qualified=qualified,
        training_gate=False, task_training_qualified=False, NN_training_supported=False,
        edge_probe=probe, edge_contract=edge_contract, binding=spec, contracts=contract, trials=trials,
        native_conformance_claimed=False, stage3_qualified=False,
        scope="single_authored_source_edge_probe_only_not_rest_task_or_NN_layout_competence")
    _write(output/"qualification.json", report)
    _write(output/"validated-bank.json", dict(bank, edge_qualification=report, training_gate=False,
        physical_signature_sha256=spec["physical_signature_sha256"]))
    _save_traces(output, {arm+"_"+name: value for arm, trace in traces.items() for name, value in trace.items()})
    return report


def _gpu(c, budget, output, supervisor):
    _phase(budget, "compile")
    _request_guard(c)
    if c.get("horizon_s", HORIZON) != HORIZON:
        raise ValueError("GPU task evaluation/training uses the exact 12s environment contract")
    bank = load_bank(c, supervisor, validated=c["operation"] != "validate")
    research = _research_authority(supervisor)
    tasks, spec, batches = _preflight(c, bank, budget, research=research)
    qualification = None if c["operation"] == "validate" else _admission(c, bank, supervisor, spec)
    checkpoint = _checkpoint(c, supervisor)
    _policy_guard(c, bank, spec, checkpoint, supervisor)
    native_witnesses = competence = None
    if c["operation"] == "train":
        native_witnesses = _native_admission(c, bank, spec, supervisor, budget)
        if c.get("phase", "anchor") == "layout_family":
            if research:
                competence = dict(admission="phys_only_research", bank_job=c["bank_job"],
                    qualification_sha256=_digest(qualification), physical_signature_sha256=spec["physical_signature_sha256"],
                    native_witnesses=deepcopy(native_witnesses), learned_competence_required=False)
            else:
                competence = _competence_gate(c, supervisor, checkpoint, budget)
    prior = _prior_checkpoint(c, supervisor, bank, spec) if c["operation"] == "evaluate" else None
    if checkpoint is not None and checkpoint[1]["contracts"]["environment"].get("physical_profile") != bank["physical_parameters"]:
        raise ValueError("Checkpoint physical profile differs before device construction")
    if c["operation"] == "evaluate" and checkpoint is None:
        raise ValueError("Frozen new-ABI PPO checkpoint required")
    if checkpoint is not None and bank["layout"]["partition"] != "train" and spec["layout_geometry_id"] in checkpoint[1]["curriculum"]["trained_geometry_ids"]:
        raise ValueError("Heldout layout was exposed during training")
    if prior is not None and prior["checkpoint"] is not None and checkpoint is not None:
        if prior["checkpoint"][1]["contracts"] != checkpoint[1]["contracts"]:
            raise ValueError("Frozen prior must have the exact same 636 NN/physical contract as the candidate")
    if not _headroom(budget, 420.):
        return dict(complete=False, status="COOPERATIVE_STOP", reason="Insufficient preparation/publication headroom")
    b = _device()
    all_trials, recorded, preparations, contract = {}, [], [], None
    for index, batch in enumerate(batches):
        budget.check()
        if not _headroom(budget, 420.):
            break
        env = b.Env(nworld=c["nworld"], bank=bank, tasks=batch, split="all", horizon_s=HORIZON,
            seed=c["seed"], controller=c["controller"], decimation=10, train_only=c["operation"] == "train")
        current = binding(env)
        if contract is not None and contract != current:
            raise ValueError("Network family changed across task batches")
        contract = current
        if checkpoint is not None and checkpoint[1]["contracts"] != contract:
            raise ValueError("Checkpoint differs from exact new NN/physical ABI")
        preparations.append(dict(batch=index, report=env.prep_report, tasks=batch,
            actual_GPU_source_preparation_native_intervals=env.contracts["GPU_source_preparation_intervals"]))
        if index == 0:
            with (output/"model.xml").open("x") as stream:
                stream.write(bank["fixture_metadata"]["mjcf_xml"])
        if c["operation"] == "train":
            env.validate_preparation()
            _write(output/"preparation.json", dict(batches=preparations, contracts=contract))
            return _train(b, env, c, spec, qualification, checkpoint, budget, output, contract, native_witnesses, competence)
        policies = {}
        if c["operation"] == "evaluate":
            learner, cfg, _ = _load_learner(b, c, contract, checkpoint, supervisor=supervisor)
            policies["ppo"] = b.jax.jit(lambda state: b.g.infer(learner, state.obs, config=cfg))
            if prior["checkpoint"] is not None:
                prior_learner, prior_cfg, _ = _load_learner(b, c, contract, prior["checkpoint"], supervisor=supervisor)
                policies["frozen_prior"] = b.jax.jit(lambda state: b.g.infer(prior_learner, state.obs, config=prior_cfg))
                if prior["packet_ref"] is None:
                    prior["packet_ref"] = _prior_packet(c, budget, output, prior["checkpoint"], spec)
                    prior["comparison"]["video_requires_separate_pose_opt_packet"] = True
        trials, traces = _trials(b, env, c | dict(task_list=batch), spec, budget, policies)
        if "frozen_prior" in trials:
            for row in trials["frozen_prior"]["metrics"]:
                row["policy_state_sha256"] = prior["checkpoint"][1]["state_sha256"]
        recorded.append((batch[0], trials, traces))
        for arm, trial in trials.items():
            total = all_trials.setdefault(arm, dict(metrics=[], batch_statuses=[]))
            total["metrics"].extend([dict(row, batch=index) for row in trial["metrics"]])
            total["batch_statuses"].append(trial["status"])
        del env
        b.jax.clear_caches()
        if any(trial["status"]["cooperative_headroom_stop"] for trial in trials.values()):
            break
    _write(output/"preparation.json", dict(batches=preparations, contracts=contract))
    if c["operation"] == "train":
        return dict(complete=False, status="COOPERATIVE_STOP", reason="Preparation headroom exhausted before training")
    for trial in all_trials.values():
        statuses = trial["batch_statuses"]
        trial["status"] = dict(complete=len(statuses) == len(batches),
            cooperative_headroom_stop=len(statuses) != len(batches) or any(s["cooperative_headroom_stop"] for s in statuses))
    if c["operation"] == "validate":
        report = _qualification(spec, bank, all_trials)
        accepted = deepcopy(bank)
        # Authored-pose flags remain false: strict factory provenance is NOT
        # rewritten as dynamic evidence. Qualification has its own sealed scope.
        accepted.update(task_qualification=report, training_gate=report["training_gate"],
            physical_signature_sha256=spec["physical_signature_sha256"])
        _write(output/"validated-bank.json", accepted)
        _write(output/"qualification.json", report)
        _save_traces(output, {f"batch_{i}_{arm}_{name}": value for i, (_, _, traces) in enumerate(recorded)
            for arm, trace in traces.items() for name, value in trace.items()})
        return dict(report, complete=bool(all_trials) and all(trial["status"]["complete"] for trial in all_trials.values()))
    # Every catalog trial, including failed rows, is retained. The display's
    # nworld panels select each originally requested world's task from its full
    # source batch, not a success-filtered subset.
    arms, trace_output = {}, {}
    arm_names = ("zero", "positive", "ppo", "frozen_prior") if prior["checkpoint"] is not None else ("zero", "positive", "ppo")
    for arm in arm_names:
        selected = []
        for world in range(c["nworld"]):
            task = tasks[world % len(tasks)]
            trial = next(((trials[arm], traces[arm]) for bt, trials, traces in recorded if bt == task and arm in trials), None)
            if trial is None:
                break
            selected.append((trial[0], trial[1], world))
        if len(selected) != c["nworld"]:
            continue
        steps = min(item[0]["status"]["actual_inner_steps"] for item in selected)
        # Partial catalog runs are not displayable; do not synthesize missing
        # states by padding or claim rows match a truncated terminal trace.
        if any(item[0]["status"]["actual_inner_steps"] != steps for item in selected):
            continue
        rows = [trial["metrics"][world] for trial, _, world in selected]
        cooperative = any(trial["status"]["cooperative_headroom_stop"] for trial, _, _ in selected)
        terminal_success = all(row.get("physical_valid") is True and row.get("task_success") is True
            and row.get("failure") == 0 and not row.get("operational_abort", True) for row in rows)
        ending = ("COOPERATIVE_STOP" if cooperative else "HORIZON" if steps == STEPS else
            "PHYSICAL_TERMINAL_SUCCESS" if terminal_success else "PHYSICAL_TERMINAL_FAILURE")
        arms[arm] = dict(metrics=rows, status=dict(complete=True, status=ending, actual_inner_steps=steps,
            horizon_executed=steps == STEPS, cooperative_headroom_stop=cooperative))
        if arm == "frozen_prior":
            arms[arm]["prior_packet"] = prior["packet_ref"]
        for name in selected[0][1]:
            trace_output[arm+"_"+name] = selected[0][1][name] if name == "time_s" else np.stack(
                [trace[name][:, world] for _, trace, world in selected], axis=1)
    cooperative = len(recorded) != len(batches) or any(trial["status"]["cooperative_headroom_stop"]
        for _, trials, _ in recorded for trial in trials.values())
    catalog_complete = len(recorded) == len(batches) and all(set(trials) == set(arm_names)
        and all(trial["status"]["complete"] and not trial["status"]["cooperative_headroom_stop"]
            for trial in trials.values()) for _, trials, _ in recorded)
    complete = catalog_complete and len(arms) == len(arm_names) and not cooperative
    comparisons = []
    for left, right in ((left, right) for index, left in enumerate(arm_names) for right in arm_names[index+1:]):
        for a, other in zip(arms.get(left, {}).get("metrics", []), arms.get(right, {}).get("metrics", [])):
            matched_success = (a["match_signature"] == other["match_signature"]
                and all(row.get("physical_valid") is True and row.get("task_success") is True for row in (a, other)))
            keys = ("phase_group_torque_squared_Nm2_s", "phase_work_J", "phase_jerk_squared_rad2_s5",
                "phase_force_impulse_Ns", "phase_applied_force_impulse_Ns", "phase_slip_integral_m",
                "phase_edge_fraction_integral_s", "phase_applied_edge_fraction_integral_s")
            comparisons.append(dict(world=a["world"], arms=[left, right], matched_success=matched_success,
                integrals={arm: {key: row.get(key) for key in keys} for arm, row in ((left, a), (right, other))}
                    if matched_success else None))
    report = dict(schema="contact_task_evaluation_v1", complete=complete, catalog_complete=catalog_complete,
        status="COOPERATIVE_STOP" if cooperative else "EVALUATION_FINISHED" if complete else "CATALOG_EVALUATION_FINISHED",
        contracts=contract,
        binding={key: spec[key] for key in ("layout_geometry_id", "physical_signature_sha256", "model_xml_sha256")},
        arms=arms, catalog_trials=all_trials, stats_adaptation=False, optimizer_updates=0,
        layout_id=bank["layout"]["id"], partition=bank["layout"]["partition"], seed=c["seed"],
        trained_geometry_ids=checkpoint[1]["curriculum"]["trained_geometry_ids"],
        strategy_comparisons=comparisons, physical_policy_qualification=False,
        frozen_checkpoint=dict(job=c["checkpoint_job"], artifact=c["checkpoint"], sha256=checkpoint[1]["state_sha256"]),
        prior_comparison=prior["comparison"],
        quality_scope="matched_success_only_physical_integrals_no_naturalness_score")
    if "research_scope" in spec:
        report.update(research_scope=spec["research_scope"], scope_digest=spec["scope_digest"], whole_family_qualified=False)
    trace_output.update({f"batch_{index}_{arm}_{name}": value for index, (_, _, traces) in enumerate(recorded)
        for arm, trace in traces.items() for name, value in trace.items()})
    _save_traces(output, trace_output)
    _write(output/"evaluation.json", report)
    return report


def _run_guard(c, budget, output, supervisor):
    budget.check()
    _request_guard(c)
    from scripts.contact_task_campaign import OPERATIONS, QUOTA_CONTRACT, QUOTA_VERSION
    operation = c.get("operation")
    output = Path(output)
    if (c != budget.job["config"] or output != Path(budget.job["output"])
            or output != Path(supervisor.directory)/budget.job["id"] or output != output.resolve()
            or not output.is_dir() or ("pose_opt" if operation == "import_checkpoint" and
                getattr(supervisor, "authorization_id", None) == "macro2-research-mode-v2" else OPERATIONS.get(operation)) != c.get("mode")
            or c.get("quota_contract") != QUOTA_CONTRACT or type(c.get("quota_version")) is not int
            or c["quota_version"] != QUOTA_VERSION):
        raise ValueError("Require current proven contact-task job/config/output/frozen quota")
    authority = getattr(supervisor, "authorization_id", None)
    if (not isinstance(authority, str) or authority not in AUTHORITIES
            or getattr(supervisor, "worker_module", None) != AUTHORITIES[authority]):
        raise ValueError("Historical supervisors may never execute contact-task jobs")
    supervisor.integrity(budget.job)
    if operation in ("legacy_probe", "import", "legacy_video"):
        if c.get("task_list") is not None:
            raise ValueError("Legacy comparisons/recording imports require absent contact tasks; no 459/718-to-636 conversion")
        return operation
    if c.get("variant", 0) != 0 or c.get("action_scale", 1.) != 1. or c.get("reward_variant", "rest") != "rest":
        raise ValueError("No legacy variants, actuator scaling or reward substitution")
    if c.get("model_variant", "goal_relative") != "goal_relative":
        raise ValueError("Contact tasks never select legacy model/observation variants")
    if c.get("repeats", 1) != 1:
        raise ValueError("Contact task repeats are not implemented or quota multipliers")
    return operation


def run(c, budget, output, supervisor):
    """Host hook. STOP, deadlines and ownership errors always propagate."""
    output = Path(output)
    operation = _run_guard(c, budget, output, supervisor)
    if operation == "import_checkpoint":
        from scripts.research_import import import_checkpoint
        return import_checkpoint(c, budget, output, supervisor)
    if operation in ("legacy_probe", "import", "legacy_video"):
        budget.check()
        module = importlib.import_module("scripts.contact_task_legacy")
        name = {"legacy_probe": "run", "import": "import_recording", "legacy_video": "legacy_video"}[operation]
        return getattr(module, name)(c, budget, output, supervisor)
    if operation == "monitor_probe":
        duration = min(15., max(0., budget.job["runtime_cap_s"]-5.5-
            (time.clock_gettime(time.CLOCK_BOOTTIME)-budget._started_clock)))
        end = time.monotonic()+duration
        while time.monotonic() < end:
            budget.check()
            time.sleep(min(.05, max(0., end-time.monotonic())))
        return dict(complete=True, status="MONITOR_PROBE", duration_cap_s=15., optimizer_updates=0, physics_steps=0)
    if operation == "author":
        budget.check()
        if c.get("phase") == "research_nominal":
            raise ValueError("Restricted author derivation requires the Research dispatcher, never pose optimization")
        from boulder_v1.contact_task_layout import author_bank
        bank = author_bank(c, budget)
        _bank_identity(bank, c)
        _write(output/"bank.json", bank)
        with (output/"model.xml").open("x") as stream:
            stream.write(bank["fixture_metadata"]["mjcf_xml"])
        return dict(complete=bank["authoring"]["complete"], status="ADMISSION_ONLY", training_gate=False,
            physical_validated=False, authoring=bank["authoring"], RL_transitions=0)
    if operation in ("validate", "train", "evaluate"):
        return _gpu(c, budget, output, supervisor)
    if operation == "export":
        if c.get("native_control") == "closed_loop":
            from scripts.contact_task_policy import export
            return export(c, budget, output, supervisor)
        return export_prior(c, budget, output, supervisor)
    if operation == "select":
        return select(c, budget, output, supervisor)
    if operation == "edge_gpu":
        return edge_gpu(c, budget, output, supervisor)
    if operation in ("native", "edge_native", "edge_author"):
        if c.get("layout_id") == "test_support" and operation != "edge_author":
            raise NotImplementedError("Native test needs a fixed selected-actor adapter; no unselected/positive test exposure")
        budget.check()
        _phase(budget, "run")
        module = importlib.import_module("scripts.contact_task_native")
        name = "run" if operation == "native" else operation
        hook = getattr(module, name, None)
        if hook is None:
            raise NotImplementedError("Contact task Native/edge hook not available: "+name)
        return hook(c, budget, output, supervisor)
    if operation == "video":
        _phase(budget, "encode")
        from scripts.contact_task_video import video
        return video(c, budget, output, supervisor)
    raise NotImplementedError("Contact-task operation not implemented: "+str(operation))
