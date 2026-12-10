"""Operator-driven local C-independent experiment. No queue, cloud or auto-promotion.

Run as ``python -m scripts.train_c_independent``. JSON inputs are pinned by
the SHA-256 of their exact bytes. Plan schema (numbers below are illustrative,
NOT approved budgets):

    {"schema":"c_independent_plan_v2", "session":"/absolute/new/session",
     "family":"connected", "model_sha256":"...", "seeds":[42,43],
     "source_sha256":"...", "runtime_sha256":"...",
     "worlds":8, "horizon":8, "substeps":1, "commit_rollouts":1,
     "stage_ppo_decisions":[64,128], "ppo_cap":1024, "bc_updates":4,
     "train":{"path":"/absolute/train", "sha256":"..."},
     "development":{"path":"/absolute/dev", "sha256":"..."},
     "baseline":{"path":"/absolute/arm-a.json", "sha256":"..."}}

Stage decisions are cumulative per (PPO arm, seed), not per invocation.
Use ``identity`` in the intended runtime and review ``inspect`` first. For each
arm/stage separately review and pin the exact approval body shown by inspect.
Inspection does not issue approvals. Source pins cover worktree Python sources
and named build inputs; runtime pins cover metadata, not device/driver attestation:

    {"schema":"c_independent_approval_v2", "plan_sha256":"...", "arm":"B", "stage":1,
     "ppo_decisions_per_arm_seed":64, "ppo_cap":1024, "bc_updates_per_seed":0,
     "requires":["admitted_source"]}

Arms: A report, B scratch PPO, C scratch PPO+RSI, D offline BC, E D+PPO,
F D+PPO+RSI. Stage 0 approves D only: 0 PPO decisions and the exact BC updates.
B can start stage 1 regardless of teacher qualification; C needs RSI, not D.
E/F require the matched D cohort and F also needs RSI. B/C/E/F must all finish
a stage at every seed before any arm advances. No budget is reassigned.
One decision is one 2 ms physics tick. GAE uses actual elapsed time with
gamma=.99 and lambda=.95 per 20 ms, not per decision.
``run`` does exactly one segment. A session-local STOP file blocks a new
segment, not one in flight. Retain the last printed manifest and state pins.
Dynamics are not checkpointed: every segment starts freshly from its pinned
bank. An interrupted reserved segment blocks further training; no automatic
retry/refund. The journal assumes an operator-controlled local filesystem.

Dataset adapter: c_independent_demonstrations.load_bundle(path,
expected_sha256=...) must return a verified (manifest, arrays) pair. Manifest:
bank, family, model_sha256 and ordered physical case records. ``present``
counts captured teacher ticks (including failed witnesses; excludes source
preparation). ``valid`` selects exact BC labels. Nonzero RSI rows are the first,
middle (upper median), and last eligible tick in each labeled train stage and
qualified lane. Keep their union in lane/tick order; never substitute a neighboring,
development, final, or failed-witness row. Previous action must be representable.
Numeric ``snapshot__*`` arrays are passed prefix-stripped. Time zero is the
full loaded pre-action source for every case, including unqualified witnesses.
The standard demo bundle still requires all fields of its wire schema. A
missing/rejected source is not replaced. No final-bank input is accepted.
``inspect`` reports host-only counts and the selected train case/stage/ticks;
null means optional inputs are unavailable, zero means no eligible rows. This
is not fresh carrier admission: validate all sources and every selected RSI
row on the intended carrier before treating results as physical evidence.

Arm A is a pinned external JSON report, not a run: schema
c_independent_baseline_v1, arm A, bank development, family/model_sha256,
development_sha256, start_kind full_loaded, duration_s, and rows in dataset
case order (each with case_id and boolean success). Duration is physical time,
not decisions; the baseline controller may use a different cadence. The
report author is responsible for actually using those starts and duration.
``baseline-from-demo`` emits a report from a pinned connected development
capture without rerunning the teacher or claiming replay parity or qualification.

``evaluate`` defaults to deterministic mean actions. Repeat ``--stochastic-seed``
for a declared, ordered list of paired policy draws instead. Fix this list and
comparison criteria before looking at outcomes; reuse the same list, ordered
development cases, and horizon across matched endpoints. Action RNG is independent
of arm, stage, training seed and early stops. No auto-reveal or final-bank access.
Retain every case/draw, report guarded success/failure/timeout first, and compare
time/work for jointly successful pairs separately from failures. An operational
abort is invalid evidence, not physical failure. ``--trace-dir`` writes per-draw,
per-lane renderer inputs including the initial state and the terminal endpoint.
"""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
from importlib import metadata, util
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
from types import MappingProxyType


PLAN = "c_independent_plan_v2"
APPROVAL = "c_independent_approval_v2"
BASELINE = "c_independent_baseline_v1"
WIDTH = 56
DT, HORIZON_STEPS = .002, 4150
PPO_TIMING = MappingProxyType(dict(gamma=.99, gae_lambda=.95, discount_dt=.02))
PPO_ARMS = ("B", "C", "E", "F")
ARMS = ("B", "C", "D", "E", "F")
BC_ARMS = ("D", "E", "F")
RSI_ARMS = ("C", "F")
EPOCHS, MINIBATCHES = 4, 4
INT32_MAX = (1 << 31) - 1
PIN_KEYS = ("manifest_sha256", "state_sha256")
RSI_STAGES = ("unloaded", "separated", "above", "destination_touch", "destination_loaded")
ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("jax", "jaxlib", "optax", "chex", "mujoco", "mujoco-mjx", "mujoco-warp", "warp-lang", "numpy",
            "scipy", "ml-dtypes", *(f"jax-cuda{v}-{k}" for v in (12, 13) for k in ("plugin", "pjrt")))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(value, lower=0, upper=INT32_MAX):
    return type(value) is int and lower <= value <= upper


def sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def canonical(value):
    path = Path(value).absolute()
    require(path == path.resolve(), f"Expected canonical path: {path}")
    return path


def unique_object(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "Duplicate JSON key")
    return obj


def json_bytes(obj):
    return (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def read_json(path, pin=None):
    with os.fdopen(os.open(canonical(path), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
        require(stat.S_ISREG(os.fstat(stream.fileno()).st_mode), "Expected regular JSON file")
        raw = stream.read()
    require(pin is None or (sha256(pin) and hashlib.sha256(raw).hexdigest() == pin),
            f"JSON SHA-256 pin mismatch: {path}")
    obj = json.loads(raw, object_pairs_hook=unique_object)
    require(isinstance(obj, dict), "Expected JSON object")
    json_bytes(obj)  # Reject non-finite JSON numbers, including overflow.
    return obj


def execution_identity(root=ROOT):
    """Local bytes and distribution metadata only; this never imports a backend."""
    package = root / "src/boulder_v1"
    paths = [root / name for name in ("scripts/train_c_independent.py", "scripts/c_independent_demonstrations.py",
                                      "pyproject.toml", "requirements-gpu.lock")]
    paths.extend(package.rglob("*.py"))
    require(all(package.joinpath(name) in paths for name in ("c_independent_env.py", "gpu_learning.py")),
            "Independent carrier/learner source missing")
    sources = {p.relative_to(root).as_posix(): hashlib.sha256(canonical(p).read_bytes()).hexdigest() for p in paths}
    versions = dict.fromkeys(PACKAGES)
    for dist in metadata.distributions():
        name = re.sub(r"[-_.]+", "-", (dist.metadata.get("Name") or "").lower())
        if name in versions or name.startswith("nvidia-"):
            require(versions.get(name) is None, f"Ambiguous runtime distribution: {name}")
            versions[name] = dist.version
    env_keys = ("JAX_PLATFORMS", "JAX_ENABLE_X64", "JAX_DEFAULT_PRNG_IMPL", "CUDA_VISIBLE_DEVICES", "XLA_FLAGS")
    runtime = dict(python=sys.version, platform=sys.platform, packages=versions,
                   environment={k: os.environ.get(k) for k in env_keys})
    return dict(source_sha256=hashlib.sha256(json_bytes(sources)).hexdigest(),
                runtime_sha256=hashlib.sha256(json_bytes(runtime)).hexdigest(), runtime=runtime)


def check_execution(plan):
    actual = execution_identity()
    for key in ("source_sha256", "runtime_sha256"):
        require(plan[key] == actual[key], f"Local {key} differs from the pinned plan; regenerate identity before approval")


def read_plan(path, pin):
    require(sha256(pin), "Explicit plan SHA-256 required")
    p = read_json(path, pin)
    keys = ("schema session family model_sha256 source_sha256 runtime_sha256 seeds worlds horizon substeps commit_rollouts "
            "stage_ppo_decisions ppo_cap bc_updates train development baseline").split()
    require(set(p) == set(keys) and p["schema"] == PLAN and p["family"] == "connected"
            and all(sha256(p[k]) for k in ("model_sha256", "source_sha256", "runtime_sha256")),
            "Invalid C-independent plan or execution pins")
    session = canonical(p["session"])
    require(str(session) == p["session"], "Session must be an absolute canonical path")
    require(isinstance(p["seeds"], list) and p["seeds"] and all(integer(s) for s in p["seeds"])
            and len(set(p["seeds"])) == len(p["seeds"]), "Require distinct matched seeds")
    require(type(p["substeps"]) is int and p["substeps"] == 1, "Independent protocol requires one 2 ms tick per decision")
    require(integer(p["worlds"], 1, 4096) and all(integer(p[k], 1) for k in ("horizon", "commit_rollouts", "bc_updates"))
            and integer(p["ppo_cap"], 1, (1 << 63) - 1), "Invalid budget or execution dimensions")
    # PPO uses four minibatches per epoch; no dropped/rounded decisions.
    samples = p["worlds"] * p["horizon"]
    require(samples % MINIBATCHES == 0, "Rollout size must divide into four minibatches")
    increment = segment_decisions(p)
    stages = p["stage_ppo_decisions"]
    require(isinstance(stages, list) and stages and all(integer(s, 1) and s % increment == 0 for s in stages)
            and all(a < b for a, b in zip(stages, stages[1:])),
            "Stages must be increasing exact multiples of one commit's PPO decisions")
    require(stages[-1] * len(PPO_ARMS) * len(p["seeds"]) <= p["ppo_cap"],
            "Matched PPO schedule exceeds aggregate cap")
    require(stages[-1] // samples * EPOCHS * MINIBATCHES <= INT32_MAX, "PPO optimizer counter would overflow")
    for key in ("train", "development", "baseline"):
        ref = p[key]
        require(isinstance(ref, dict) and set(ref) == {"path", "sha256"} and sha256(ref["sha256"])
                and str(canonical(ref["path"])) == ref["path"], f"Require absolute pinned {key} input")
    require(p["train"]["sha256"] != p["development"]["sha256"], "Train and development must be separate bundles")
    return p


def segment_decisions(plan):
    return plan["worlds"] * plan["horizon"] * plan["commit_rollouts"]


def case_id(value):
    return integer(value) or (isinstance(value, str) and bool(value))


def baseline_report(p):
    ref = p["baseline"]
    report = read_json(ref["path"], ref["sha256"])
    expected = dict(schema=BASELINE, arm="A", bank="development", family=p["family"],
                    model_sha256=p["model_sha256"], development_sha256=p["development"]["sha256"],
                    start_kind="full_loaded")
    rows = report.get("rows")
    duration = report.get("duration_s")
    require(all(report.get(k) == v for k, v in expected.items()) and type(duration) in (int, float)
            and math.isclose(duration, HORIZON_STEPS * DT, rel_tol=0., abs_tol=1e-9)
            and isinstance(rows, list) and rows and all(isinstance(r, dict) and case_id(r.get("case_id"))
                and type(r.get("success")) is bool for r in rows)
            and len({r["case_id"] for r in rows}) == len(rows), "Arm A report is not bound to the development protocol")
    return report


@dataclass(frozen=True)
class Bank:
    cases: tuple
    outcomes: tuple
    physical_keys: frozenset
    dt: float
    start_obs: object
    source: MappingProxyType
    rsi: MappingProxyType
    bc_obs: object
    bc_actions: object
    capture_ticks: int
    bc_count: int | None
    rsi_count: int | None
    rsi_selection: tuple


def load_bank(plan, bank, loader=None, *, bc=False, rsi=False, summarize=False):
    import numpy as np

    require(bank in ("train", "development"), "Final/unknown bank is not part of this driver")
    require(bank == "train" or not (bc or rsi), "BC and RSI are train-only")
    if loader is None:
        from scripts.c_independent_demonstrations import load_bundle as loader
    ref = plan[bank]
    manifest, arrays = loader(canonical(ref["path"]), expected_sha256=ref["sha256"])
    require(manifest.get("bank") == bank and manifest.get("family") == plan["family"]
            and manifest.get("model_sha256") == plan["model_sha256"] and manifest.get("dt_s") == DT,
            "Dataset bank/family/model/cadence mismatch")
    cases = manifest.get("cases")
    require(isinstance(cases, list) and cases and all(isinstance(c, dict) and case_id(c.get("case_id"))
            and sha256(c.get("physical_key")) for c in cases), "Require ordered physical case IDs")
    ids = tuple(c["case_id"] for c in cases)
    physical = frozenset(c["physical_key"] for c in cases)
    require(len(set(ids)) == len(physical) == len(ids), "Duplicate case IDs or physical conditions")
    obs, present = (np.asarray(arrays[k]) for k in ("obs", "present"))
    require(present.ndim == 2 and present.shape[0] == len(ids) and present.shape[1] > 0
            and present.dtype.kind == "b" and present[:, 0].all() and obs.ndim == 3
            and obs.shape[:2] == present.shape and obs.shape[-1] > 0 and obs.dtype.kind == "f"
            and np.isfinite(obs[:, 0]).all(), "Invalid pre-action observations or missing admitted source rows")
    fields = {k.removeprefix("snapshot__"): np.asarray(v) for k, v in arrays.items() if k.startswith("snapshot__")}
    zero = ("unload_ticks", "separated_ticks", "separated", "destination_loaded", "stable_ticks", "previous_action")
    require({"bad", "full_reference_n", "initial_source_n", *zero} <= fields.keys()
            and "" not in fields and all(v.shape[:2] == present.shape and v.dtype.kind in "biuf" for v in fields.values())
            and all(fields[k].shape == present.shape for k in ("bad", "full_reference_n", "initial_source_n"))
            and fields["bad"].dtype.kind == "b" and fields["previous_action"].shape == (*present.shape, WIDTH),
            "Missing or invalid numeric snapshot arrays")

    def immutable(x):
        return np.frombuffer(x.tobytes(), dtype=x.dtype).reshape(x.shape)

    source = MappingProxyType({k: immutable(v[:, 0]) for k, v in fields.items()})
    require(all(np.isfinite(v).all() for v in source.values()) and not source["bad"].any()
            and np.all(source["full_reference_n"] > 0)
            and np.all(source["initial_source_n"] >= .8 * source["full_reference_n"])
            and not any(source[k].any() for k in zero),
            "Time-zero state is not an intact full loaded source")
    rsi_rows = MappingProxyType({})
    bc_obs = bc_actions = None
    bc_count = rsi_count = None
    selection = []
    bc_keys = {"valid", "representable", "action"}
    stage_keys = [f"stage__{stage}" for stage in RSI_STAGES]
    qualification = all(type(c.get("qualified")) is bool for c in cases)
    can_summarize = summarize and bank == "train" and qualification and "previous_representable" in arrays
    count_bc = bc or (can_summarize and bc_keys <= arrays.keys())
    count_rsi = rsi or (can_summarize and all(k in arrays for k in stage_keys))
    if count_bc or count_rsi:
        require(qualification, "Require explicit witness qualification")
        qualified = np.asarray([c["qualified"] for c in cases])[:, None]
        require("previous_representable" in arrays, "Missing previous-action mask for BC/RSI")
        previous = np.asarray(arrays["previous_representable"])
        require(previous.dtype.kind == "b" and previous.shape == present.shape, "Invalid previous-action mask")
        eligible = present & qualified & previous & ~fields["bad"]
    if count_bc:
        require(bc_keys <= arrays.keys(), "Missing BC label fields")
        valid, exact, action = (np.asarray(arrays[k]) for k in ("valid", "representable", "action"))
        require(all(m.dtype.kind == "b" and m.shape == present.shape for m in (valid, exact))
                and not np.any(valid & ~(eligible & exact))
                and action.shape == (*present.shape, WIDTH) and action.dtype.kind == "f"
                and np.isfinite(obs[valid]).all() and np.isfinite(action[valid]).all()
                and not np.any(np.abs(action[valid]) > 1), "Invalid exact BC observations, actions or masks")
        bc_count = int(valid.sum())
        if bc:
            bc_obs, bc_actions = immutable(obs[valid]), immutable(action[valid])
    if count_rsi:
        require(all(k in arrays for k in stage_keys), "Missing RSI stage masks")
        masks = [np.asarray(arrays[k]) for k in stage_keys]
        require(all(m.dtype.kind == "b" and m.shape == present.shape and not np.any(m & ~eligible)
                    for m in masks), "Invalid RSI stage masks")
        selected = np.zeros_like(present)
        for lane in np.flatnonzero(qualified[:, 0]):
            for stage, mask in zip(RSI_STAGES, masks, strict=True):
                ticks = np.flatnonzero(mask[lane, 1:]) + 1  # The full source is a separate bank entry.
                if ticks.size:
                    picks = np.unique(ticks[[0, len(ticks) // 2, -1]])
                    selected[lane, picks] = True
                    selection.append((ids[lane], stage, tuple(picks.tolist())))
        rsi_count = int(selected.sum())
        require(all(np.isfinite(v[selected]).all() for v in fields.values())
                and not np.any(np.abs(fields["previous_action"][selected]) > 1), "Invalid RSI snapshot or previous action")
        if rsi:
            rsi_rows = MappingProxyType({k: immutable(v[selected]) for k, v in fields.items()})
    outcomes = tuple((c.get("outcome"), c.get("ticks"), c.get("failure_code")) for c in cases)
    return Bank(ids, outcomes, physical, manifest["dt_s"], immutable(obs[:, 0]), source, rsi_rows,
                 bc_obs, bc_actions, int(present.sum()), bc_count, rsi_count, tuple(selection))


def baseline_from_demo(model_sha256, development):
    plan = dict(family="connected", model_sha256=model_sha256, development=development)
    bank = load_bank(plan, "development")
    rows = []
    for case, (outcome, ticks, failure) in zip(bank.cases, bank.outcomes, strict=True):
        physical = outcome in ("success", "failure") or (outcome == "timeout" and ticks == HORIZON_STEPS)
        require(integer(ticks, 1, HORIZON_STEPS) and physical,
                f"Case {case} has no physical result at the baseline horizon: {outcome}")
        rows.append(dict(case_id=case, success=outcome == "success", outcome=outcome, failure=failure, ticks=ticks))
    return dict(schema=BASELINE, arm="A", bank="development", family="connected", model_sha256=model_sha256,
                development_sha256=development["sha256"], start_kind="full_loaded", duration_s=HORIZON_STEPS * DT,
                provenance="captured_development_teacher", rows=rows)


def check_cases(a_report, *, train=None, development=None):
    ids = tuple(r["case_id"] for r in a_report["rows"])
    require(train is None or set(ids).isdisjoint(train.cases), "Train and development case IDs overlap")
    require(development is None or ids == development.cases, "Arm A and development case order differ")
    require(train is None or development is None or train.physical_keys.isdisjoint(development.physical_keys),
            "Physical conditions overlap between train and development")


def check_duration(env, baseline):
    require(type(env.horizon_steps) is int and env.horizon_steps == HORIZON_STEPS
            and math.isclose(env.decision_dt, DT, rel_tol=1e-6)
            and math.isclose(env.horizon_steps * env.decision_dt, baseline["duration_s"], rel_tol=1e-6),
            "Carrier must use 2 ms decisions and match the Arm A physical horizon")


def approval_body(plan, plan_pin, arm, stage):
    require(arm in ARMS and integer(stage, 0, len(plan["stage_ppo_decisions"])) and (stage == 0) == (arm == "D"),
            "Invalid approval arm/stage")
    gates = ["admitted_source"]
    if arm in BC_ARMS:
        gates.append("qualified_bc")
    if arm in RSI_ARMS:
        gates.append("qualified_rsi")
    if arm in ("E", "F"):
        gates.append("matched_d_cohort")
    if stage > 1:
        gates.append("previous_matched_ppo_stage")
    return dict(schema=APPROVAL, plan_sha256=plan_pin, arm=arm, stage=stage, requires=gates, ppo_cap=plan["ppo_cap"],
                ppo_decisions_per_arm_seed=plan["stage_ppo_decisions"][stage - 1] if stage else 0,
                bc_updates_per_seed=0 if stage else plan["bc_updates"])


def approval_for(plan, plan_pin, arm, stage, path, pin):
    require(sha256(pin), "Explicit approval pin required")
    expected = approval_body(plan, plan_pin, arm, stage)
    require(json_bytes(read_json(path, pin)) == json_bytes(expected),
            "Approval must confirm the exact arm, stage, conditions, PPO budget, cap and BC attempts")
    return expected["ppo_decisions_per_arm_seed"]


def atomic_write(path, obj):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".c-independent-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(json_bytes(obj))
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
            sync_directory(path.parent)
        finally:
            temporary.unlink(missing_ok=True)


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def session(plan, pin, *, create=False):
    root = canonical(plan["session"])
    if create:
        try:
            root.mkdir(mode=0o700)
            sync_directory(root.parent)
        except FileExistsError:
            pass
    # Local POSIX lock held across the reservation, update, and commit.
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        journal = root / "journal.json"
        if create and not journal.exists():
            require(not any(root.iterdir()), "Session directory must start empty")
            atomic_write(journal, dict(plan_sha256=pin, approvals={}, commits=[], pending=None))
        record = read_json(journal)
        require(record.get("plan_sha256") == pin, "Session plan is immutable")
        yield root, record
    finally:
        os.close(fd)


def receipts(record, arm, seed):
    return [c for c in record["commits"] if c["arm"] == arm and c["seed"] == seed]


def checkpoint_pins(receipt):
    return tuple(receipt[k] for k in PIN_KEYS)


def verify_pins(receipt, pins):
    require(len(pins) == 2 and all(sha256(p) for p in pins) and pins == checkpoint_pins(receipt),
            "Supply both exact checkpoint pins from the selected commit")


class AttemptBudget:
    def __init__(self, count):
        self.remaining = count

    def charge(self, key):
        require(key == "optimizer_updates" and self.remaining > 0, "Optimizer attempt budget exhausted")
        self.remaining -= 1


class LocalLearner:
    """Thin adapter over the repository's collector, PPO transaction and checkpoint APIs."""

    def __init__(self):
        spec = util.find_spec("boulder_v1")
        require(spec is not None and spec.origin is not None
                and Path(spec.origin).resolve() == ROOT / "src/boulder_v1/__init__.py",
                "boulder_v1 must be imported from the pinned worktree")
        import jax
        import numpy as np
        from boulder_v1 import gpu_learning as g

        self.g, self.jax, self.np = g, jax, np
        try:
            self.config = g.PPOConfig(action_size=WIDTH, active_actions=WIDTH, normalization=g.FROZEN_IDENTITY, initial_std=.02,
                                      epochs=EPOCHS, minibatches=MINIBATCHES, **PPO_TIMING)
        except (ValueError, TypeError) as exc:
            raise ValueError("gpu_learning must support native 56-action PPO and elapsed-time GAE") from exc
        from boulder_v1.c_connected_fixture import build_connected_fixture
        from boulder_v1.c_independent_env import CIndependentEnv

        self.fixture = build_connected_fixture()
        self.carrier = CIndependentEnv

    def environment(self, plan, bank, split, *, seed, rsi=False):
        require(self.fixture.cm.model_sha256 == plan["model_sha256"], "Compiled fixture model hash mismatch")
        worlds = len(bank.cases) if split == "development" else plan["worlds"]
        env = self.carrier(self.fixture, worlds, family=plan["family"], eval_bank=split, seed=seed,
                           substeps=plan["substeps"], snapshots=dict(bank.rsi) if rsi else None,
                           source_snapshots=dict(bank.source))
        require(env.n == worlds and env.action_size == env.active_actions == WIDTH
                and env.observation_size == bank.start_obs.shape[-1] and math.isclose(env.dt, bank.dt, rel_tol=1e-6)
                and math.isclose(env.decision_dt, DT, rel_tol=1e-6),
                "Independent carrier action/observation/cadence ABI mismatch")
        return env

    def contracts(self, plan, pin, env):
        g = self.g
        # Bank/RSI selection is experiment provenance, not policy inference ABI.
        contracts = {k: env.contracts[k] for k in ("model_abi", "profile", "observation", "action")}
        contracts.update(normalization=g.frozen_identity_contract(env.observation_size),
            environment=dict(protocol=PLAN, carrier=env.contracts["environment"], substeps=plan["substeps"], dt=float(env.dt),
                             decision_dt=float(env.decision_dt), horizon_steps=env.horizon_steps,
                             matmul_precision="highest"),
            input_session=dict(plan_sha256=pin, train_sha256=plan["train"]["sha256"],
                               development_sha256=plan["development"]["sha256"], source_sha256=plan["source_sha256"],
                               runtime_sha256=plan["runtime_sha256"]))
        return json.loads(json_bytes(contracts))

    def counters(self, learner):
        return {k: int(getattr(learner, k)) for k in ("step", "accepted", "rejected", "rollouts",
                "environment_transitions", "bc_attempts", "bc_accepted", "bc_samples")}

    def restore(self, root, receipt, contracts):
        path = root / receipt["checkpoint"]
        manifest_pin, state_pin = checkpoint_pins(receipt)
        learner, config, manifest = self.g.load_checkpoint(path, expected_contracts=contracts,
            expected_manifest_sha256=manifest_pin, expected_state_sha256=state_pin)
        require(config == self.config and manifest["curriculum"] == receipt["identity"]
                and manifest["policy_sha256"] == receipt["policy_sha256"]
                and self.counters(learner) == receipt["counters"], "Checkpoint protocol/identity/counters mismatch")
        return learner

    def bc(self, learner, bank, updates):
        # The shared BC helper is legacy 26-wide and fits observation stats.
        # Train the same tanh actor on offline actions, with identity stats and
        # the same full-cohort finite/KL transaction; keep PPO Adam fresh.
        import jax.numpy as jp

        g, cfg = self.g, self.config
        obs, target = jp.asarray(bank.bc_obs), jp.asarray(bank.bc_actions)
        require(len(obs) * updates <= INT32_MAX, "BC sample counter would overflow")

        @self.jax.jit
        def update(current):
            mean, log_std, value = g.actor_critic(current.params, obs, cfg.actor_mean_bound)
            full = g.Batch(obs, mean, jp.zeros_like(value), mean, log_std, value, jp.zeros_like(value), value)

            def imitation(params):
                mu, _, _ = g.actor_critic(params, obs, cfg.actor_mean_bound)
                return jp.mean(jp.square(jp.tanh(mu) - target))

            loss, grads = self.jax.value_and_grad(imitation)(current.params)
            return g.transactional_update(current, grads, full, cfg, loss_finite=jp.isfinite(loss))

        initial = learner
        for _ in range(updates):
            learner, metrics = update(learner)
            require(bool(metrics["proposal_finite"]), "Nonfinite BC proposal")
        require(int(learner.accepted) > 0, "No BC proposal accepted; scratch fallback forbidden")
        return initial._replace(params=learner.params, opt_state=g.optimizer(cfg).init(learner.params),
            bc_attempts=learner.step, bc_accepted=learner.accepted,
            bc_samples=jp.asarray(len(obs) * updates, dtype=initial.bc_samples.dtype))

    def ppo(self, plan, env, learner):
        g, cfg = self.g, self.config
        state = env.initial()
        self.check_start(env, state)
        budget = AttemptBudget(plan["commit_rollouts"] * cfg.epochs * cfg.minibatches)
        collect, update = g.training_kernels(env, plan["horizon"], cfg)

        def checked_collect(state, learner):
            import jax.numpy as jp

            after, learner, rollout = collect(state, learner)
            finite = jp.stack([jp.all(jp.isfinite(x)) for x in (*rollout, after.obs)]).all()
            require(bool(finite & ~jp.any(after.operational_abort) & ~jp.any(rollout.operational_abort)),
                    "Operational abort or nonfinite rollout; refuse update")
            require(bool(jp.all(jp.isclose(rollout.duration, DT, rtol=1e-6, atol=0.))),
                    "PPO rollout did not advance 2 ms per decision")
            return after, learner, rollout

        _, learner, metrics = g.train(env, state, learner=learner, config=cfg, updates=plan["commit_rollouts"],
            horizon=plan["horizon"], budget=budget, kernels=(checked_collect, update))
        require(not budget.remaining and bool(metrics["proposals_finite"]), "Incomplete/nonfinite PPO segment")
        return learner, {k: self.np.asarray(v).item() for k, v in metrics.items()}

    def check_start(self, env, state):
        np = self.np
        require(state.obs.shape == (env.n, env.observation_size) and np.isfinite(state.obs).all()
                 and not np.any(state.done) and not np.any(state.operational_abort), "Carrier refused pinned start admission")

    def evaluate(self, env, bank, learner, *, action_seeds=(), capture_trace=False):
        import jax.numpy as jp

        np, g = self.np, self.g
        jax = self.jax
        state = env.initial()
        self.check_start(env, state)
        # Confirm all ordered pre-action sources, not just successful witnesses.
        require(not np.any(state.ticks) and np.allclose(state.obs, bank.start_obs, rtol=1e-5, atol=1e-6),
                "Evaluation did not restore the ordered full loaded starts")
        require(env.action_size == env.active_actions == self.config.action_size == WIDTH,
                "Frozen evaluation action ABI mismatch")

        def frame(ep):
            return dict(**env.trace_fields(ep), anchors=ep.dynamics.anchors, eq_active=ep.dynamics.data.eq_active,
                        ticks=ep.ticks, done=ep.done, success=ep.success, failure=ep.failure, terminated=ep.terminated)

        @jax.jit
        def run(start, policy, seed):
            root_key = jax.random.PRNGKey(seed) if action_seeds else None

            def interval(current, tick):
                active = ~current.done
                key = None if root_key is None else jax.random.fold_in(root_key, tick)
                action = g.infer(policy, current.obs, config=self.config, key=key)
                after = env.step(current, action)
                abort = after.operational_abort | (active & ~jp.isfinite(action).all(1))
                finite = jp.isfinite(after.obs).all() & jp.isfinite(after.episode_metrics).all()
                clock = ((after.ticks == current.ticks + active) & (active | after.done)
                         & jp.isclose(after.elapsed, jp.where(active, DT, 0.), rtol=1e-6, atol=0.))
                return after, (active, after.elapsed, abort, finite, clock, frame(after) if capture_trace else None)

            final, tape = jax.lax.scan(interval, start, jp.arange(env.horizon_steps))
            return (final.done, final.success, final.failure, final.terminated, final.episode_metrics), tape

        initial_frame = jax.device_get(frame(state)) if capture_trace else None
        runs = []
        for seed in action_seeds or (None,):
            (done, success, failure, terminated, metrics), tape = jax.device_get(run(state, learner, np.uint32(seed or 0)))
            active, elapsed, aborted, finite, clock, trace = tape
            require(np.all(finite) and not np.any(aborted),
                    f"Evaluation operational abort or nonfinite endpoint (action seed {seed}); not a physical result")
            require(np.all(done) and np.all(clock), "Evaluation did not finish on the 2 ms clock")
            decisions = np.sum(active, axis=0)
            seconds = np.sum(elapsed, axis=0, dtype=np.float64)
            physical_failure = failure != 0
            require(not np.any(success & physical_failure) and np.array_equal(terminated, success | physical_failure)
                    and np.all(terminated | (decisions == env.horizon_steps)), "Inconsistent physical evaluation outcome")
            rows = [dict(case_id=case, action_seed=seed, done=True, success=bool(success[i]), failure=int(failure[i]),
                         outcome="success" if success[i] else "failure" if physical_failure[i] else "timeout",
                         decisions=int(decisions[i]), simulated_seconds=float(seconds[i]),
                         success_time_s=float(seconds[i]) if success[i] else None,
                         metrics=dict(zip(env.metric_names, metrics[i].tolist(), strict=True)))
                    for i, case in enumerate(bank.cases)]
            if capture_trace:
                trace = {k: np.concatenate((np.asarray(initial_frame[k])[None], v), axis=0) for k, v in trace.items()}
            runs.append((seed, rows, trace))
        return runs


def run_segment(plan, pin, args, *, runtime_factory=LocalLearner, loader=None):
    arm, seed, stage = args.arm, args.seed, args.stage
    require(arm in ARMS and seed in plan["seeds"] and (stage == 0) == (arm == "D"), "Arm/seed/stage not in matched plan")
    target = approval_for(plan, pin, arm, stage, args.approval, args.approval_sha256)
    check_execution(plan)
    baseline = baseline_report(plan)
    with session(plan, pin, create=True) as (root, record):
        require(not os.path.lexists(root / "STOP"), "STOP present; no new segment started")
        require(record["pending"] is None, "Unresolved segment reservation; no retry or budget refund")
        approval_key = f"{arm}:{stage}"
        previous_approval = record["approvals"].get(approval_key)
        require(previous_approval in (None, args.approval_sha256), "Arm/stage approval is immutable once used")
        own = receipts(record, arm, seed)
        latest = own[-1] if own else None
        origin = latest
        spent = 0 if latest is None else latest["ppo_decisions"]
        delta = segment_decisions(plan) if stage else 0
        if stage:
            before = plan["stage_ppo_decisions"][stage - 2] if stage > 1 else 0
            required = [("D", s, 0) for s in plan["seeds"]] if arm in BC_ARMS else []
            if stage > 1:
                required += [(a, s, before) for a in PPO_ARMS for s in plan["seeds"]]
            require(all(any(c["ppo_decisions"] == amount for c in receipts(record, a, s))
                        for a, s, amount in required), "Previous matched stage has not committed for every arm/seed")
            require(before <= spent < spent + delta <= target, "Stage already complete or segment exceeds exact approval")
            if origin is None and arm in BC_ARMS:
                origin = receipts(record, "D", seed)[-1]
        else:
            require(latest is None, "BC-only checkpoint already committed")
        require(sum(c["ppo_delta"] for c in record["commits"]) + delta <= plan["ppo_cap"], "Aggregate PPO cap exhausted")
        pins = (args.manifest_sha256, args.state_sha256)
        if origin is not None:
            verify_pins(origin, pins)
        else:
            require(pins == (None, None), "Fresh scratch/BC run cannot load a checkpoint")
        bank = load_bank(plan, "train", loader, bc=arm in BC_ARMS, rsi=arm in RSI_ARMS)
        check_cases(baseline, train=bank)
        require(plan["worlds"] >= len(bank.cases), "Training worlds must cover every admitted source at initial reset")
        if arm in BC_ARMS:
            require(len(bank.bc_obs) > 0, "No qualified train BC rows; scratch fallback is forbidden")
            require(len(bank.bc_obs) * plan["bc_updates"] <= INT32_MAX, "BC sample counter would overflow")
        if arm in RSI_ARMS:
            require(bank.rsi_count > 0, "No qualified nonzero train RSI rows; source-only fallback is forbidden")
        engine = runtime_factory()
        # Matching seed and segment index, regardless of arm or stage approvals.
        reset_seed = (seed + len(own)) % (INT32_MAX + 1)
        with engine.jax.default_matmul_precision("highest"):
            env = engine.environment(plan, bank, "train", seed=reset_seed, rsi=arm in RSI_ARMS)
            contracts = engine.contracts(plan, pin, env)
            check_duration(env, baseline)
            learner = (engine.g.init_learner(env.observation_size, seed=seed, config=engine.config)
                       if origin is None else engine.restore(root, origin, contracts))
            before_counters = engine.counters(learner)
            require(before_counters["environment_transitions"] == spent, "Parent PPO decision counter mismatch")
            name = f"{arm}-{seed}-segment-{len(own) + 1:06d}"
            checkpoint = root / name
            require(not os.path.lexists(checkpoint) and not os.path.lexists(root / "STOP"),
                    "Checkpoint already exists or STOP present")
            identity = dict(arm=arm, seed=seed, reset_seed=reset_seed, stage=stage, ppo_decisions=spent + delta,
                            plan_sha256=pin, approval_sha256=args.approval_sha256,
                            parent=None if origin is None else dict(zip(PIN_KEYS, checkpoint_pins(origin))))
            record["approvals"][approval_key] = args.approval_sha256
            record["pending"] = dict(identity=identity, ppo_reserved=delta, checkpoint=name)
            atomic_write(root / "journal.json", record)
            if arm == "D":
                learner, metrics = engine.bc(learner, bank, plan["bc_updates"]), {}
            else:
                learner, metrics = engine.ppo(plan, env, learner)
            counts = engine.counters(learner)
            attempts = plan["commit_rollouts"] * engine.config.epochs * engine.config.minibatches if stage else 0
            require(counts["environment_transitions"] == spent + delta
                    and counts["rollouts"] - before_counters["rollouts"] == (plan["commit_rollouts"] if stage else 0)
                    and counts["step"] - before_counters["step"] == attempts
                    and counts["step"] == counts["accepted"] + counts["rejected"], "Committed PPO counters differ from exact segment")
            if arm in BC_ARMS:
                require(counts["bc_attempts"] == plan["bc_updates"] and 0 < counts["bc_accepted"] <= counts["bc_attempts"]
                        and counts["bc_samples"] == plan["bc_updates"] * len(bank.bc_obs), "BC attribution mismatch")
            else:
                require(not any(counts[k] for k in ("bc_attempts", "bc_accepted", "bc_samples")), "Scratch arm contains BC")
            # Shared collection cost is reported once per dataset, not charged as PPO or repeated on inheritance.
            costs = dict(ppo_decisions=spent + delta, bc_online_decisions=0,
                         offline_train_bundle_capture_ticks=bank.capture_ticks)
            manifest = engine.g.save_checkpoint(checkpoint, learner, config=engine.config, contracts=contracts,
                                                curriculum=identity, external_cost_totals=costs)
            receipt = dict(arm=arm, seed=seed, stage=stage, checkpoint=name, ppo_decisions=spent + delta, ppo_delta=delta,
                identity=identity, counters=counts, metrics=metrics, bc_online_decisions=0,
                offline_train_bundle_capture_ticks=bank.capture_ticks,
                offline_train_bundle_sha256=plan["train"]["sha256"], policy_sha256=manifest["policy_sha256"],
                manifest_sha256=engine.g.checkpoint_manifest_sha256(manifest), state_sha256=manifest["state_sha256"])
            # Validate the bytes before publishing the commit and releasing the reservation.
            engine.g.read_checkpoint(checkpoint, expected_manifest_sha256=receipt["manifest_sha256"],
                                     expected_state_sha256=receipt["state_sha256"])
            record["commits"].append(receipt)
            record["pending"] = None
            atomic_write(root / "journal.json", record)
            return receipt


def export_evaluation_traces(output, cm, model_pin, runs):
    import numpy as np

    xml = cm.xml.encode()
    require(hashlib.sha256(xml).hexdigest() == model_pin, "Trace fixture XML hash mismatch")
    model = cm.native
    clips = []
    for seed, rows, trace in runs:
        draw = "deterministic" if seed is None else f"stochastic-{seed}"
        for lane, row in enumerate(rows):
            count = row["decisions"] + 1
            clip = {k: v[:count, lane] for k, v in trace.items()}
            required = dict(qpos=(count, model.nq), time=(count,), anchors=(count, model.neq, 11),
                            eq_active=(count, model.neq))
            require(all(clip[k].shape == shape for k, shape in required.items())
                    and all(clip[k].dtype.kind in "fiu" for k in ("qpos", "time", "anchors"))
                    and all(v.dtype.kind in "bfiu" and np.isfinite(v).all() for v in clip.values())
                    and np.isin(clip["eq_active"], (0, 1)).all()
                    and np.allclose(np.diff(clip["time"]), DT, rtol=0., atol=2e-6)
                    and np.array_equal(clip["ticks"], np.arange(count))
                    and clip["done"][-1] and not clip["done"][:-1].any(), "Invalid measured trace endpoints")
            if type(row["case_id"]) is int:
                clip["case"] = np.full(count, row["case_id"])
            clip["episode_metric_names"] = np.asarray(tuple(row["metrics"]))
            clips.append((Path(draw) / f"lane-{lane:03d}", row, clip))
    output.mkdir(mode=0o700)
    for rel, row, clip in clips:
        directory = output / rel
        directory.mkdir(parents=True)
        (directory / "model.xml").write_bytes(xml)
        path = directory / "unified-trace.npz"
        np.savez_compressed(path, **clip)
        row.update(trace_dir=str(rel), trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def evaluate_stage(plan, pin, args, *, runtime_factory=LocalLearner, loader=None):
    arm, seed, stage = args.arm, args.seed, args.stage
    require(arm in ARMS and seed in plan["seeds"] and integer(stage, 0, len(plan["stage_ppo_decisions"]))
            and (stage == 0) == (arm == "D"), "Invalid evaluation target")
    action_seeds = tuple(args.stochastic_seed)
    require(all(integer(s) for s in action_seeds) and len(set(action_seeds)) == len(action_seeds),
            "Require distinct stochastic action seeds between 0 and 2147483647")
    output = args.trace_dir
    if output is not None:
        output = canonical(output)
        require(output.parent.is_dir() and not os.path.lexists(output), "Trace directory must be new with an existing parent")
    check_execution(plan)
    amount = plan["stage_ppo_decisions"][stage - 1] if stage else 0
    baseline = baseline_report(plan)
    with session(plan, pin) as (root, record):
        candidates = [c for c in receipts(record, arm, seed) if c["stage"] == stage and c["ppo_decisions"] == amount]
        require(len(candidates) == 1, "No complete checkpoint at the selected stage endpoint")
        receipt, = candidates
        verify_pins(receipt, (args.manifest_sha256, args.state_sha256))
        bank = load_bank(plan, "development", loader)
        check_cases(baseline, development=bank)
        engine = runtime_factory()
        with engine.jax.default_matmul_precision("highest"):
            env = engine.environment(plan, bank, "development", seed=0)
            check_duration(env, baseline)
            contracts = engine.contracts(plan, pin, env)
            learner = engine.restore(root, receipt, contracts)
            runs = engine.evaluate(env, bank, learner, action_seeds=action_seeds, capture_trace=output is not None)
        if output is not None:
            export_evaluation_traces(output, env.cm, plan["model_sha256"], runs)
        rows = [row for _, draw_rows, _ in runs for row in draw_rows]
        return dict(schema="c_independent_frozen_eval_v2", arm=arm, seed=seed, stage=stage, bank="development",
                    plan_sha256=pin, development_sha256=plan["development"]["sha256"], start_kind="full_loaded",
                    baseline_sha256=plan["baseline"]["sha256"], model_sha256=plan["model_sha256"], rows=rows,
                    mode="paired_stochastic_no_reset" if action_seeds else "deterministic_mean_no_reset",
                    stochastic_seeds=list(action_seeds), action_rng="jax_fold_in_seed_by_tick_ordered_lanes_v1" if action_seeds else None,
                    trace_root=None if output is None else str(output),
                    horizon_steps=env.horizon_steps, duration_s=baseline["duration_s"], policy_sha256=receipt["policy_sha256"],
                    manifest_sha256=args.manifest_sha256, state_sha256=args.state_sha256,
                    ppo_decisions=amount, evaluation_decisions=sum(r["decisions"] for r in rows), optimizer_updates=0)


def main(argv=None):
    description, protocol = __doc__.split("\n\n", 1)
    parser = argparse.ArgumentParser(description=description, epilog=protocol,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("identity", help="Print worktree/runtime pins without importing JAX")
    builder = commands.add_parser("prepare", help="Write a new pinned plan and Arm A report; does not authorize training")
    for bank in ("train", "development"):
        builder.add_argument(f"--{bank}", required=True, type=Path)
        builder.add_argument(f"--{bank}-sha256", required=True)
    builder.add_argument("--model-sha256", required=True)
    builder.add_argument("--session", required=True, type=Path)
    builder.add_argument("--output", required=True, type=Path)
    builder.add_argument("--seeds", required=True, nargs="+", type=int)
    for dimension in ("worlds", "horizon", "commit-rollouts", "bc-updates"):
        builder.add_argument(f"--{dimension}", required=True, type=int)
    builder.add_argument("--stages", required=True, nargs="+", type=int)
    body = commands.add_parser("approval-body", help="Print the exact approval body for operator review, without authorizing it")
    body.add_argument("--plan", required=True, type=Path)
    body.add_argument("--plan-sha256", required=True)
    body.add_argument("--arm", required=True, choices=ARMS)
    body.add_argument("--stage", required=True, type=int)
    archive = commands.add_parser("baseline-from-demo", help="Print Arm A JSON from a pinned development capture")
    archive.add_argument("--development", required=True, type=Path)
    archive.add_argument("--development-sha256", required=True)
    archive.add_argument("--model-sha256", required=True)
    for command, help_text in (("inspect", "Validate data pins and print budgets and unsigned approval bodies without JAX"),
                               ("run", "Execute one approved local checkpoint segment"),
                               ("evaluate", "Frozen development evaluation of a pinned stage endpoint")):
        sub = commands.add_parser(command, help=help_text)
        sub.add_argument("--plan", required=True, type=Path)
        sub.add_argument("--plan-sha256", required=True)
        if command != "inspect":
            sub.add_argument("--allow-gpu", required=True, action="store_true",
                             help="Explicitly allow local JAX/carrier execution")
            sub.add_argument("--arm", required=True, choices=ARMS)
            sub.add_argument("--seed", required=True, type=int)
            sub.add_argument("--stage", required=True, type=int)
            sub.add_argument("--manifest-sha256", required=command == "evaluate")
            sub.add_argument("--state-sha256", required=command == "evaluate")
        if command == "run":
            sub.add_argument("--approval", required=True, type=Path)
            sub.add_argument("--approval-sha256", required=True)
        if command == "evaluate":
            sub.add_argument("--stochastic-seed", action="append", type=int, default=[],
                             help="Repeat for an ordered paired action-seed list (otherwise deterministic mean)")
            sub.add_argument("--trace-dir", type=Path, help="New directory for per-draw, per-lane unified renderer inputs")
    args = parser.parse_args(argv)
    try:
        if args.command == "identity":
            output = execution_identity()
        elif args.command == "prepare":
            out = canonical(args.output)
            baseline_path = out.with_name(out.stem+"-arm-a.json")
            require(out.parent.is_dir() and not os.path.lexists(out) and not os.path.lexists(baseline_path),
                    "Plan and Arm A report must be new paths in an existing directory")
            ident = execution_identity()
            plan = dict(schema=PLAN,session=str(canonical(args.session)),family="connected",model_sha256=args.model_sha256,
                        source_sha256=ident["source_sha256"],runtime_sha256=ident["runtime_sha256"],seeds=args.seeds,
                        worlds=args.worlds,horizon=args.horizon,commit_rollouts=args.commit_rollouts,substeps=1,
                        bc_updates=args.bc_updates,stage_ppo_decisions=args.stages,
                        ppo_cap=max(args.stages)*len(PPO_ARMS)*len(args.seeds))
            for bank in ("train","development"):
                plan[bank] = dict(path=str(canonical(getattr(args,bank))),sha256=getattr(args,bank+"_sha256"))
            a = baseline_from_demo(args.model_sha256,plan["development"])
            check_cases(a,train=load_bank(plan,"train"),development=load_bank(plan,"development"))
            a_bytes = json_bytes(a)
            plan["baseline"] = dict(path=str(baseline_path),sha256=hashlib.sha256(a_bytes).hexdigest())
            plan_bytes = json_bytes(plan)
            plan_pin = hashlib.sha256(plan_bytes).hexdigest()
            # Validate the same wire plan used by run before publishing either file.
            with tempfile.NamedTemporaryFile(dir=out.parent) as candidate:
                candidate.write(plan_bytes)
                candidate.flush()
                read_plan(candidate.name,plan_pin)
            with baseline_path.open("xb") as stream:
                stream.write(a_bytes)
            with out.open("xb") as stream:
                stream.write(plan_bytes)
            output = dict(path=str(out),plan_sha256=plan_pin,baseline=plan["baseline"],authorized=False)
        elif args.command == "baseline-from-demo":
            output = baseline_from_demo(args.model_sha256, dict(path=args.development, sha256=args.development_sha256))
        else:
            plan = read_plan(args.plan, args.plan_sha256)
            if args.command == "approval-body":
                output = approval_body(plan,args.plan_sha256,args.arm,args.stage)
            elif args.command == "inspect":
                baseline = baseline_report(plan)
                train = load_bank(plan, "train", summarize=True)
                development = load_bank(plan, "development")
                check_cases(baseline, train=train, development=development)
                require(plan["worlds"] >= len(train.cases), "Training worlds must cover every admitted source at initial reset")
                output = dict(plan=plan, ppo_decisions_per_commit=segment_decisions(plan),
                              total_planned_ppo_decisions=len(PPO_ARMS) * len(plan["seeds"]) * plan["stage_ppo_decisions"][-1],
                              offline_train_bundle_capture_ticks=train.capture_ticks, qualified_bc_rows=train.bc_count,
                              qualified_rsi_rows=train.rsi_count,
                              rsi_selection=[dict(case_id=case, stage=stage, ticks=list(ticks))
                                             for case, stage, ticks in train.rsi_selection], baseline=baseline,
                              decision_dt_s=DT, evaluation_decisions_per_case_max=HORIZON_STEPS, ppo_timing=dict(PPO_TIMING),
                              approval_bodies=[approval_body(plan, args.plan_sha256, arm, stage)
                                               for stage in range(len(plan["stage_ppo_decisions"]) + 1)
                                               for arm in (("D",) if stage == 0 else PPO_ARMS)])
            else:
                command = run_segment if args.command == "run" else evaluate_stage
                output = command(plan, args.plan_sha256, args)
        print(json_bytes(output).decode(), end="")
    except (ValueError, OSError, RuntimeError, ImportError, KeyError, TypeError) as exc:
        parser.exit(2, f"c-independent: {exc}\n")


if __name__ == "__main__":
    main()
