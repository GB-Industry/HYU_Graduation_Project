"""V2-only, authorization-pinned numeric initializers. Never execute old sources.

The host owns authorization creation, normalization and resource/result sealing.
``rules['source_spec'][import_key]`` contains source_root (old job directory),
job, checkpoint, state, sources (509 prepare169 / 508 prior41 members), and files
(six relative pins).
Every file pin must also occur identically in rules['old_account_sha256'].
No historical Supervisor or ledger is opened, and no old success is inferred.
"""
from copy import deepcopy
import hashlib
import importlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import stat
import zipfile

import numpy as np

from scripts import contact_task_policy as policy
from scripts import contact_task_worker as w
from scripts.stage1_campaign import checked, read_json

AUTH_ID = "macro2-research-mode-v2"
WORKER = "scripts.contact_task_worker"
SOURCES = {"prepare169": 509, "prior41": 508}
APPROVED = {
    "prepare169": ("a787402aff1a4a0e81b2b0ec18209e5b", "checkpoint-0000000169", "failed"),
    "prior41": ("aeae840d921a448481d27b7d406a8b03", "checkpoint-0000000041", "succeeded"),
}
# Reviewed owner-only changes: authority/nominal scope, PPO horizon and scientific
# admission. These epochs do not alter physics, controller math, observation, reward, learner or locks.
REVIEWED_OWNER_SOURCES = {"scripts/contact_task_worker.py": frozenset((
    "0e75812108e8a21b587655aceda91fe7daf56cca614830ad79eab2ca1cf61292",
    "d5077743b554ee88d783a3dc3c08fc40d99d32c11e0f69501d95df1ff091cd65"))}
# Reviewed against those exact archived epochs: only opt-in brake dispatch/ABI
# and brake-only metrics; legacy task_space arithmetic and observations unchanged.
# The new pure module has no archived counterpart. No other source gets an exception.
REVIEWED_BRAKE_SOURCES = {
    "scripts/contact_task_native.py": "93c4a43a4c57415a95976be39afb258d17c7dd8cbaafa8eb69a78b8f6fdebabe",
    "src/boulder_v1/gpu_contact_task_env.py": "c42d909d15a4edb86db863adab1bd93feae3d99528a83346494429dac6b4e2e9"}
REVIEWED_BRAKE_BRIDGES = {
    "scripts/contact_task_native.py": "8eef854b964ae0e6d2f823083bcedbfcdd2e4c855a6f59f6b71fb9b4ae07ee7c",
    "src/boulder_v1/gpu_contact_task_env.py": "2aa2d787dcdd4a32d9f153b1a12f049d7c64eff1e0021ee5cfc8bb5b6f716ce5",
    "src/boulder_v1/contact_task_brake.py": "0928daf3625092250aeb0b59462142218c78f1e2e654ca0939cf5b916b3f440a"}
# Reviewed legacy9 paths retain their arithmetic, contacts, observations and
# rewards. Only explicit stance dispatch, motor-only impedance, diagnostic/adopted
# factories and descriptors differ. No learner, lock or ordinary H8 exceptions.
# Separate exact-target review. Never change the brake02 provenance epoch above.
REVIEWED_STANCE_BRIDGES = {
    "scripts/contact_task_native.py": "f329dca23ab69f2b5b16c8827ccab2f16281dc2eeb125f7831ca087795271799",
    "src/boulder_v1/gpu_contact_task_env.py": "3195b17caafde2c8ea1cffca62b30c726add9287b3ea78da361201eecddb017c",
    "src/boulder_v1/contact_task_brake.py": "66e869468e89a81cce9f1bad6addac62bd13f359e8c9f87f8309a3c02fd82898",
    "src/boulder_v1/contact_task_stance.py": "3cea0bdeee0728ab3e0129b9d9b8c3821de3d29005576e623227e4bad5801ff1",
    "src/boulder_v1/contact_task_contact.py": "9dff1a85215e1165ed38cbe1052609fc3561767283c9cf4d122238f21e5930d8"}
# Separate reviewed reward-units epoch. Native/controller/contact math is byte
# identical to the stance epoch; only adopted-stance rewards opt into v3 units,
# with diagnostic pre-reset training failure counts. No learner/lock exception.
# Never use this map to reconstruct the old brake02 or b8 provenance bytes.
REVIEWED_REWARD_BRIDGES = {
    **REVIEWED_STANCE_BRIDGES,
    "src/boulder_v1/gpu_contact_task_env.py": "3908ac4a955b21f517f656ee70c4802cf64db2810c1356f3ddc5613b0bafb0ab",
    "src/boulder_v1/contact_task_reward.py": "7c40a2c4c53013d52dcadbb76a42a836b7e171babef768e7aa503d61fa2ed1fc"}
# Exact opt-in support-target branches. Historical maps above remain frozen and
# are still used verbatim to reconstruct 02/b8/78 provenance, never this epoch.
REVIEWED_TARGET_BRIDGES = {
    **REVIEWED_REWARD_BRIDGES,
    "scripts/contact_task_native.py": "1d214154f8fc4744c5285aa0cd92936cffd1314e0384d99e31e244d4a9f5d64f",
    "src/boulder_v1/gpu_contact_task_env.py": "b1a3337991c36c4d45508679a497b9d7aed8e132d5d0ffe5b2f8a1907ed83fd7",
    "src/boulder_v1/contact_task_brake.py": "5b0fcbc39995e0ef9c73f0a4df66d305a0031a65015d6ca46c73ea81bcd84955",
    "src/boulder_v1/contact_task_stance.py": "2e157e0a887993ac6e68e1b5f2fc5da27493d425e28071e67e31aba92d54ee67",
    "src/boulder_v1/contact_task_reward.py": "81161d9eb56e256fc93952e1ff85d7d655871cf13c869c5d53acc53159970c54"}
# Separate opt-in Native target NN epoch. Historical provenance maps above stay
# byte-for-byte frozen. No learner, environment, physics or dependency exception.
REVIEWED_NATIVE_TARGET_BRIDGES = {
    **REVIEWED_TARGET_BRIDGES,
    "scripts/contact_task_native.py": "810a3056cfd557fb061e13a9f33b851b4634b64fe021d46e80abfc7de1e76496",
    "scripts/contact_task_worker.py": "130c78b89da027958cc8d2db67384b011878cd61fbbff6909476dc3f1e7ad4cc"}
# Separate inference-only distribution/hand-release encoder epoch. No physics,
# learner, reward, locks, historical maps or provenance bytes are replaced.
REVIEWED_GAUSSIAN_TARGET_BRIDGES = {
    **REVIEWED_NATIVE_TARGET_BRIDGES,
    "scripts/contact_task_native.py": "f750e14d883193a85867e0202e3d3feea323c34651cf190f45a244d5a0d663c1",
    "scripts/contact_task_worker.py": "4df974a52954f303b888e0f4cb4d12de866fbd94ad2e6f69fa7343d38e0c7765",
    "scripts/contact_task_target_policy.py": "a0cafa161abcff1f4e1db2ef7db1ed2a22042b43c799c1ed7e81605a6113c5f3"}
# Separate bounded reach/calibration/edge epoch. Old modes retain their math;
# these pins permit historical numeric provenance, NEVER physical admission.
REVIEWED_PROGRESSION_SOURCES = {
    **REVIEWED_BRAKE_SOURCES,
    "src/boulder_v1/contact_task_edge.py": "f202f0223032e9c8954863069af7d92e019559ec1444c33c65b77ee14eb3b92f"}
REVIEWED_PROGRESSION_BRIDGES = {
    **REVIEWED_GAUSSIAN_TARGET_BRIDGES,
    "scripts/contact_task_worker.py": "17604ecbaa024afc03b828d0e91786606fbc3be53142f70a8c58fa7e9066829d",
    "scripts/contact_task_native.py": "656aad5514ed39bbfc9aefda3763b25b57dbffa855dff3eb566c60c629377662",
    "src/boulder_v1/contact_task_brake.py": "182d89077466885a6011d5bec162efcc1610f1c1cf71ccdd187b0587222d34b2",
    "src/boulder_v1/contact_task_stance.py": "f7db690f592fa4a2c4d5c7f88e64c777d948d51d3669e35b58a028da13bb2dc0",
    "src/boulder_v1/contact_task_contact.py": "ae73a7a80bcb470a420b029bf752ab032eca63206b852df06bf191a223e33d1a",
    "src/boulder_v1/contact_task_reward.py": "6d44e9daf0d7d831702078ebb5982569a25dff1a1e083c700cfab4ff7d4dd967",
    "src/boulder_v1/contact_task_edge.py": "13c8f15337e03450bd277f65d053110a407f9d1e88990cce4d21941147bf7722",
    "src/boulder_v1/gpu_contact_task_env.py": "cbcf3294e6e93582e5840ac4b1ed7a98f3c826b798b0add0bbab5134197b2eec"}
# The first reach trial retained the original reference tau; the next exact
# epoch changes ONLY the new selected-arm reference servo, not motor authority.
REVIEWED_REACH_TRACKING_BRIDGES = {
    **REVIEWED_PROGRESSION_BRIDGES,
    "src/boulder_v1/contact_task_stance.py": "4f1d766051907916b18481d8854ccc39cb501bb0ddc87eb8f3e76ade6f2ba4f9"}
REVIEWED_REACH_CLEARANCE_BRIDGES = {
    **REVIEWED_REACH_TRACKING_BRIDGES,
    "src/boulder_v1/contact_task_stance.py": "8cadeeec9a2a63bdc7f178ad97428774951757791ef509b2cc2726c4993eaefb"}
# Explicit Reach20-only budget/portable transfer extension. Prior maps above are
# immutable provenance; no legacy controller, learner, reward or lock is changed.
REVIEWED_REACH20_BRIDGES = {
    **REVIEWED_REACH_CLEARANCE_BRIDGES,
    "scripts/contact_task_worker.py": "a1e474277c863733f2a181440cfb85857e97498fbbf125040272c8310645c670",
    "scripts/contact_task_native.py": "160816b9ae723cc83bc49ea6ccb8070f69ae3f2f44bf1aedd181f6723c9d38bb",
    "src/boulder_v1/contact_task_stance.py": "31c3ef4b1fc5b1005a58513c41cd010b341fb0904cf86716eff4e0b26b8e25e3",
    "src/boulder_v1/gpu_contact_task_env.py": "b9638c4c6fbb476e94f9ba83853948b8878a2264bf5207c7cf36d412d7ef0706",
    "scripts/contact_task_target_policy.py": "0a6eb7b7bd58735c008d15ff242be778b47b54f806e9578d5270d42762ef031a"}
# Post-stop observation-only repair: allocator-only Native policy feedforward,
# unchanged motor sum. The adapter pin covers exact archived numeric reads only;
# no historical provenance, physical admission or account halt is cleared.
REVIEWED_POSTSTOP_OBSERVATION_BRIDGES = {
    **REVIEWED_REACH20_BRIDGES,
    "scripts/contact_task_native.py": "726840cbca90f3b47194426cdd87f6594f3223b7dbc3abc60bc525830e2343fe",
    "scripts/contact_task_target_policy.py": "23f3232b21f9a84a440008150f41d737c20dc8e176e6ce071aaa97e6efb39e48"}
CURRENT_REVIEWED_BRIDGES = REVIEWED_POSTSTOP_OBSERVATION_BRIDGES
TARGET_SOURCE = "78a5e929bbb14547a94c2b11cf45541f"
TARGET_SOURCE_PINS = {
    "request.json": "93ac88cbfec795bdb3b037012d969088d7b7ff6b45b0df0d717b2d7bae18ff3c",
    "provenance.json": "7fc7ce75003765119bb49e472b551035d48e4c88b2eda721e83b743066ff37af",
    "checkpoint-0000000000/manifest.json": "10baff3fc52685668da4ad40e9d9a7e4c504a831cae38a197bdbb6ed86a33f92",
    "checkpoint-0000000000/state.npz": "a281af1a25fe743c334bd5a4ceb2b5a6f5cecad551d739448383dd5287b5b6d9"}
VALUE_SOURCE = "46d1ad0546ac49b9a9062895adbb2bef"
VALUE_SOURCE_CHECKPOINT = "checkpoint-0000000094"
VALUE_SOURCE_PINS = {
    "request.json": "33730d45e1837d35e4bccc233d12bc7ff0390379c18f8e218850f0eb995d1dca",
    VALUE_SOURCE_CHECKPOINT+"/manifest.json": "e34fc42b61f3e9f729d1c26e785a1548e9f0f574acff19350e5bbd0d67669e49",
    VALUE_SOURCE_CHECKPOINT+"/state.npz": "f757a5bc41ae047bd6c138776b514dd779e671ecad5eb32a86c58fbed83f4098"}
STANCE_SOURCE = "02ec1ffff78a47c0879f2538cba31028"
BRAKE_COMPATIBILITY = "reviewed_v2_brake_extension_unchanged_legacy9_environment"
BRAKE_REASON = ("Research V2 scientific architecture authority: explicit new 10-action task_space_brake controller; "
    "reviewed bridge preserves the conditional legacy9 environment, learner, observation, task, old controller math "
    "and requirements exactly. Numeric initialization is not checkpoint resumption, producer promotion or physical qualification.")
BRAKE_CHECKPOINT = "checkpoint-0000000000"
ZERO = dict.fromkeys(("episodes", "evaluation", "teacher", "policy_decisions", "native_intervals", "optimizer_updates"), 0)


def _authority(supervisor):
    rules = getattr(supervisor, "rules", {})
    if (getattr(supervisor, "authorization_id", None) != AUTH_ID
            or getattr(supervisor, "worker_module", None) != WORKER
            or rules.get("schema") != "research_local_v2"
            or rules.get("authorization_id") != AUTH_ID or rules.get("worker_module") != WORKER
            or rules.get("approval", {}).get("approved") is not True):
        raise ValueError("Checkpoint import requires actual approved Research V2 identity")


def _relative(name):
    return (isinstance(name, str) and bool(name) and "\\" not in name and "\0" not in name
        and not PurePosixPath(name).is_absolute() and str(PurePosixPath(name)) == name
        and not any(part in ("", ".", "..") for part in name.split("/")))


def _hash(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _source_spec(supervisor, key):
    _authority(supervisor)
    if not isinstance(key, str) or key not in APPROVED:
        raise ValueError("Require approved import_key prepare169 or prior41")
    spec = deepcopy(supervisor.rules.get("source_spec", {}).get(key))
    if (not isinstance(spec, dict) or set(spec) != {"source_root", "job", "checkpoint", "state", "sources", "files"}
            or not isinstance(spec["source_root"], str)):
        raise ValueError("Missing bounded authorization source_spec")
    identity, name, state = APPROVED[key]
    root = Path(spec["source_root"])
    required = {"supervisor.json", "request.json", "source.zip", "sourcezip.json", name + "/manifest.json", name + "/state.npz"}
    pins, sources = spec["files"], spec["sources"]
    if ((spec["job"], spec["checkpoint"], spec["state"]) != (identity, name, state)
            or not root.is_absolute() or root != root.resolve() or root.name != identity
            or root.is_relative_to(Path(supervisor.directory)) or Path(supervisor.directory).is_relative_to(root)
            or not isinstance(pins, dict) or set(pins) != required or not all(_hash(v) for v in pins.values())
            or not isinstance(sources, dict) or len(sources) != SOURCES[key]
            or not all(_relative(n) and _hash(v) for n, v in sources.items())
            or any(supervisor.rules.get("old_account_sha256", {}).get(str(root / n)) != v for n, v in pins.items())):
        raise ValueError("Source specification differs from approved identity/inventory/old-account pins")
    current = w._physical_sources()
    if any(sources.get(n) != sha and sources.get(n) not in REVIEWED_OWNER_SOURCES.get(n, ())
            and not (n in REVIEWED_BRAKE_BRIDGES and sha == REVIEWED_BRAKE_BRIDGES[n]
                and sources.get(n) == REVIEWED_BRAKE_SOURCES.get(n))
            and not (n in REVIEWED_STANCE_BRIDGES and sha == REVIEWED_STANCE_BRIDGES[n]
                and sources.get(n) == REVIEWED_BRAKE_SOURCES.get(n))
            and not (n in REVIEWED_REWARD_BRIDGES and sha == REVIEWED_REWARD_BRIDGES[n]
                and sources.get(n) == REVIEWED_BRAKE_SOURCES.get(n))
            and not (n in REVIEWED_TARGET_BRIDGES and sha == REVIEWED_TARGET_BRIDGES[n]
                and sources.get(n) == REVIEWED_BRAKE_SOURCES.get(n))
            and not (n in REVIEWED_NATIVE_TARGET_BRIDGES and sha == REVIEWED_NATIVE_TARGET_BRIDGES[n]
                and sources.get(n) == REVIEWED_BRAKE_SOURCES.get(n))
            and not (n in REVIEWED_GAUSSIAN_TARGET_BRIDGES and sha == REVIEWED_GAUSSIAN_TARGET_BRIDGES[n]
                and sources.get(n) == REVIEWED_BRAKE_SOURCES.get(n))
            and not (n in REVIEWED_PROGRESSION_BRIDGES and sha == REVIEWED_PROGRESSION_BRIDGES[n]
                and sources.get(n) == REVIEWED_PROGRESSION_SOURCES.get(n))
            and not (n in REVIEWED_REACH_TRACKING_BRIDGES and sha == REVIEWED_REACH_TRACKING_BRIDGES[n]
                and sources.get(n) == REVIEWED_PROGRESSION_SOURCES.get(n))
            and not (n in REVIEWED_REACH_CLEARANCE_BRIDGES and sha == REVIEWED_REACH_CLEARANCE_BRIDGES[n]
                and sources.get(n) == REVIEWED_PROGRESSION_SOURCES.get(n))
            and not (n in REVIEWED_REACH20_BRIDGES and sha == REVIEWED_REACH20_BRIDGES[n]
                and sources.get(n) == REVIEWED_PROGRESSION_SOURCES.get(n))
            and not (n in REVIEWED_POSTSTOP_OBSERVATION_BRIDGES and sha == REVIEWED_POSTSTOP_OBSERVATION_BRIDGES[n]
                and sources.get(n) == REVIEWED_PROGRESSION_SOURCES.get(n)) for n, sha in current.items()):
        raise ValueError("Archived nonowner physical/NN source mismatch or unreviewed owner source")
    return spec


def _pinned(path, sha):
    before = checked(path)
    if before.st_size > 128 * 1024**2 or w._sha(path) != sha:
        raise ValueError("Import source hash/size mismatch: " + str(path))
    after = checked(path)
    fields = ("st_dev", "st_ino", "st_mode", "st_nlink", "st_size", "st_mtime_ns", "st_ctime_ns")
    if any(getattr(before, n) != getattr(after, n) for n in fields):
        raise ValueError("Import file identity changed during verification")


def _archive(path, sources, budget):
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        if (len(members) != len(sources) or len({m.filename for m in members}) != len(sources)
                or {m.filename for m in members} != set(sources)
                or sum(m.file_size for m in members) > 128 * 1024**2):
            raise ValueError("Require exact authorized archived source inventory")
        for member in members:
            budget.check()
            kind = stat.S_IFMT(member.external_attr >> 16)
            if (not _relative(member.filename) or member.is_dir() or member.flag_bits & 1
                    or kind not in (0, stat.S_IFREG) or member.file_size > 16 * 1024**2):
                raise ValueError("Unsafe archived source member")
            digest = hashlib.sha256()
            with archive.open(member) as stream:
                while block := stream.read(1024 * 1024):
                    budget.check()
                    digest.update(block)
            if digest.hexdigest() != sources[member.filename]:
                raise ValueError("Archived source member hash mismatch")


def _numeric(path, pins, *, original=None, target_contract=None):
    for name in ("manifest.json", "state.npz"):
        _pinned(path / name, pins[name])
    manifest = read_json(path / "manifest.json")
    if original is None:
        policy._contract(manifest)
    else:
        legacy = deepcopy(manifest)
        legacy.update(contracts=original["contracts"], config=w._ppo_profile(9))
        policy._contract(legacy)
        if (manifest.get("config") != w._ppo_profile(10)
                or manifest.get("contracts") != (target_contract if target_contract is not None
                    else _brake().initializer_contract(original["contracts"]))):
            raise ValueError("Require exact new brake10 contracts, not a shape-only legacy9 promotion")
    inventory = policy.numeric_inventory()
    history = manifest.get("curriculum", {})
    if (manifest.get("arrays") != inventory or manifest.get("state_sha256") != pins["state.npz"]
            or not isinstance(history.get("jobs"), list) or not isinstance(history.get("qualification_history"), list)
            or not isinstance(history.get("trained_geometry_ids"), list)
            or not all(isinstance(v, str) for v in history["trained_geometry_ids"])):
        raise ValueError("Require full 41-leaf inventory and original curriculum/exposure data")
    with zipfile.ZipFile(path / "state.npz") as archive:
        members = archive.infolist()
        if len(members) != 41 or {m.filename for m in members} != {n + ".npy" for n in inventory}:
            raise ValueError("Invalid numeric archive inventory")
        for member in members:
            entry = inventory[member.filename[:-4]]
            size = int(np.prod(entry["shape"])) * np.dtype(entry["dtype"]).itemsize
            if member.file_size > size + 512 or member.flag_bits & 1:
                raise ValueError("Oversized/encrypted numeric leaf")
    w._numeric_state(path / "state.npz", manifest)
    with np.load(path / "state.npz", allow_pickle=False) as arrays:
        if (float(arrays["leaf_0029"]) < 0 or np.any(arrays["leaf_0031"] < 0) or float(arrays["leaf_0037"]) < 0
                or any(int(arrays[f"leaf_{i:04d}"]) < 0 for i in (9, 32, 33, 34, 35, 36))):
            raise ValueError("Invalid observation statistics or learner counters")
    for name in ("manifest.json", "state.npz"):
        _pinned(path / name, pins[name])
    return manifest


def _provenance(job, key, spec):
    result = dict(schema="research_checkpoint_import_v2", authorization_id=AUTH_ID,
        authorization_sha256=job["authorization_sha256"], import_job=job["id"], import_key=key,
        source_spec=spec, original_bytes_unchanged=True, old_producer_state=spec["state"],
        old_producer_promoted=False, inherited_qualification=False, historical_refund=False,
        initializer_only=True, fresh_physical_admission_required=True)
    bridges = {n: sha for n, sha in REVIEWED_BRAKE_BRIDGES.items() if job.get("sources", {}).get(n) == sha
        and spec["sources"].get(n) != sha}
    if bridges:
        result.update(source_compatibility=BRAKE_COMPATIBILITY, compatibility_reason=BRAKE_REASON,
            reviewed_bridge_sources=bridges)
    return result


def _receipt(key, name, provenance_sha256):
    return dict(complete=True, status="CHECKPOINT_IMPORTED", import_key=key, checkpoint=name,
        final_checkpoint=name, provenance_sha256=provenance_sha256, initializer_only=True,
        training_gate=False, physical_policy_qualification=False, stats_adaptation=False,
        optimizer_updates=0, physics_steps=0, actor_calls=0, BC_attempts=0, actual_resources=deepcopy(ZERO))


def import_checkpoint(c, budget, output, supervisor):
    """Copy only authorized original bytes; host adds/seals the zero-resource result."""
    _authority(supervisor)
    w._request_guard(c)
    budget.check()
    job, output = budget.job, Path(output)
    live = supervisor.get(job["id"])
    if (c != job["config"] or live.get("config") != c or live.get("id") != job["id"]
            or live.get("state") != "running" or live.get("output") != str(output)
            or output != output.resolve() or output != Path(job["output"])
            or output != Path(supervisor.directory) / job["id"]
            or c.get("operation") != "import_checkpoint" or c.get("mode") != "pose_opt"
            or type(c.get("updates")) is not int or c["updates"] != 0
            or type(c.get("decisions")) is not int or c["decisions"] != 0
            or any(k in c for k in ("source_spec", "source_root", "sources", "files"))
            or job.get("quota") != ZERO or budget.actual != ZERO
            or not _hash(job.get("authorization_sha256"))
            or job["authorization_sha256"] != getattr(supervisor, "_authorization_sha256", None)
            or live.get("authorization_sha256") != job["authorization_sha256"]):
        raise ValueError("Require current V2 zero-resource POSE_OPT import job/config/output")
    checked(output, directory=True)
    supervisor.integrity(job)
    key = c.get("import_key")
    spec = _source_spec(supervisor, key)
    root, name = Path(spec["source_root"]), spec["checkpoint"]
    checked(root, directory=True)
    for artifact, sha in spec["files"].items():
        budget.check()
        _pinned(root / artifact, sha)
    request, terminal, bundle = (read_json(root / n) for n in ("request.json", "supervisor.json", "sourcezip.json"))
    fingerprint = hashlib.sha256(json.dumps(dict(config=request.get("config"), sources=spec["sources"]), sort_keys=True).encode()).hexdigest()
    keys = ("id", "output", "config", "sources", "fingerprint", "authorization_sha256")
    if (any(request.get(k) != terminal.get(k) for k in keys) or request.get("id") != spec["job"]
            or request.get("output") != str(root) or request.get("sources") != spec["sources"]
            or request.get("fingerprint") != fingerprint or terminal.get("state") != spec["state"]
            or request.get("config", {}).get("mode") != "gpu_train" or request["config"].get("operation") != "train"
            or key == "prepare169" and terminal.get("details", {}).get("failure_category") != "hard_stop"
            or bundle != dict(schema="long_stage2_sourcezip_v1", sha256=spec["files"]["source.zip"], sources=spec["sources"])
            or any(terminal.get("details", {}).get("files", {}).get(n) != sha for n, sha in spec["files"].items()
                if n != "supervisor.json")):
        raise ValueError("Original terminal/request/archive/checkpoint seals differ from authorization")
    _archive(root / "source.zip", spec["sources"], budget)
    pins = {n: spec["files"][name + "/" + n] for n in ("manifest.json", "state.npz")}
    manifest = _numeric(root / name, pins)
    destination = output / name
    destination.mkdir(mode=0o700)
    for artifact, sha in pins.items():
        with (root / name / artifact).open("rb") as source, (destination / artifact).open("xb") as target:
            while block := source.read(1024 * 1024):
                budget.check()
                target.write(block)
        _pinned(destination / artifact, sha)
    if _numeric(destination, pins) != manifest:
        raise ValueError("Copied checkpoint metadata changed")
    for artifact, sha in spec["files"].items():
        _pinned(root / artifact, sha)
    budget.check()
    supervisor.integrity(job)
    if budget.actual != ZERO:
        raise ValueError("Numeric import consumed forbidden execution resources")
    w._write(output / "provenance.json", _provenance(job, key, spec))
    receipt = _receipt(key, name, w._sha(output / "provenance.json"))
    w._write(output / "import.json", receipt)
    return receipt


def imported_checkpoint(c, supervisor, contract=None, purpose="evaluate"):
    """Resolve only a new sealed import producer, never the failed old producer."""
    _authority(supervisor)
    job = supervisor.get(c.get("checkpoint_job"))
    key = job.get("config", {}).get("import_key")
    spec = _source_spec(supervisor, key)
    name = spec["checkpoint"]
    if (job.get("config", {}).get("operation") != "import_checkpoint" or job["config"].get("mode") != "pose_opt"
            or job["config"].get("updates") != 0 or job["config"].get("decisions") != 0
            or not _hash(job.get("authorization_sha256"))
            or job.get("authorization_sha256") != getattr(supervisor, "_authorization_sha256", None)
            or job.get("details", {}).get("failure_category") == "hard_stop"
            or c.get("checkpoint") != name or c.get("controller") != "task_space"
            or purpose not in ("evaluate", "train", "export", "runtime_probe")):
        raise ValueError("Require explicit new V2 imported checkpoint producer/name/purpose")
    job = w._producer(supervisor, job["id"], ("pose_opt",),
        ("provenance.json", "import.json", name + "/manifest.json", name + "/state.npz"))
    directory = Path(job["output"])
    provenance = read_json(directory / "provenance.json")
    receipt = _receipt(key, name, w._sha(directory / "provenance.json"))
    result = read_json(directory / "result.json")
    if (provenance != _provenance(job, key, spec) or read_json(directory / "import.json") != receipt
            or any(result.get(k) != v for k, v in receipt.items()) or job.get("quota") != ZERO):
        raise ValueError("New import provenance/zero-resource receipt mismatch")
    path = directory / name
    manifest = _numeric(path, {n: spec["files"][name + "/" + n] for n in ("manifest.json", "state.npz")})
    if contract is not None and manifest["contracts"] != contract:
        raise ValueError("Imported checkpoint requires exact current NN/physical/backend contracts")
    if purpose == "runtime_probe" and (c.get("updates") != 1 or c.get("horizon") != 64 or not 1 <= c.get("nworld", 0) <= 8):
        raise ValueError("Imported runtime probe is bounded to one H64 cycle and <=8 worlds")
    if purpose == "train":
        if key != "prepare169":
            raise ValueError("prior41 is a frozen comparator, not a continuation source")
        evaluated = False
        for candidate in w._own_jobs(supervisor):
            ec = candidate["config"]
            if (candidate["state"] != "succeeded" or ec.get("operation") != "evaluate"
                    or ec.get("checkpoint_job") != job["id"] or ec.get("checkpoint") != name
                    or ec.get("phase") == "research_nominal"):
                continue
            sealed = w._producer(supervisor, candidate["id"], ("gpu_eval",), ("evaluation.json",))
            report = read_json(Path(sealed["output"]) / "evaluation.json")
            evaluated |= (report.get("schema") == "contact_task_evaluation_v1" and report.get("complete") is True
                and report.get("catalog_complete") is True and "research_scope" not in report
                and report.get("stats_adaptation") is False and report.get("optimizer_updates") == 0
                and report.get("contracts") == manifest["contracts"] and report.get("frozen_checkpoint") ==
                    dict(job=job["id"], artifact=name, sha256=manifest["state_sha256"]))
        if not evaluated:
            raise ValueError("Continuation requires complete independent new-account frozen prepare169 evaluation first")
    return path, manifest


def _brake():
    # The private pure package never executes boulder_v1.__init__ or an engine.
    return importlib.import_module(w._pure().task.__package__ + ".contact_task_brake")


def _cpu_learning():
    if os.environ.get("JAX_PLATFORMS") != "cpu":
        raise ValueError("Brake initialization requires explicit CPU-only JAX selection before backend discovery")
    import jax
    if any(device.platform != "cpu" for device in jax.devices()):
        raise ValueError("Brake initialization requires CPU-only JAX selected by the V2 launcher")
    return jax, importlib.import_module(w._pure().task.__package__ + ".gpu_learning")


def _brake_config(c, supervisor):
    if (c.get("operation") != "initialize_brake" or c.get("controller") != "task_space_brake"
            or c.get("mode") != "pose_opt" or c != supervisor.validate_config(c)):
        raise ValueError("Require normalized numeric-only V2 initialize_brake config")


def _frozen_evaluation(c, supervisor, original, identity=None):
    """Authenticate current-account frozen evaluation, never historical qualification."""
    for candidate in w._own_jobs(supervisor):
        ec = candidate["config"]
        if (identity is not None and candidate["id"] != identity or candidate["state"] != "succeeded"
                or candidate.get("authorization_sha256") != supervisor._authorization_sha256
                or candidate.get("details", {}).get("failure_category") == "hard_stop"
                or ec.get("operation") != "evaluate" or ec.get("controller") != "task_space"
                or ec.get("checkpoint_job") != c["checkpoint_job"] or ec.get("checkpoint") != c["checkpoint"]
                or ec.get("phase") == "research_nominal"):
            continue
        sealed = w._producer(supervisor, candidate["id"], ("gpu_eval",), ("evaluation.json",))
        report = read_json(Path(sealed["output"]) / "evaluation.json")
        if (report.get("schema") == "contact_task_evaluation_v1" and report.get("complete") is True
                and report.get("catalog_complete") is True and "research_scope" not in report
                and report.get("stats_adaptation") is False and report.get("optimizer_updates") == 0
                and report.get("contracts") == original["contracts"] and report.get("frozen_checkpoint") ==
                    dict(job=c["checkpoint_job"], artifact=c["checkpoint"], sha256=original["state_sha256"])):
            return dict(job=sealed["id"], artifact="evaluation.json",
                sha256=sealed["details"]["files"]["evaluation.json"], authorization_sha256=sealed["authorization_sha256"])
    raise ValueError("Brake initialization requires complete authenticated current-account frozen prepare169 evaluation first")


def _brake_provenance(job, c, path, original, evaluation):
    return dict(schema="research_brake_initializer_v2", authorization_id=AUTH_ID,
        authorization_sha256=job["authorization_sha256"], initializer_job=job["id"],
        import_job=c["checkpoint_job"], import_key="prepare169", checkpoint=c["checkpoint"],
        original_manifest_sha256=w._sha(path / "manifest.json"), original_state_sha256=original["state_sha256"],
        import_provenance_sha256=w._sha(path.parent / "provenance.json"), frozen_evaluation=evaluation,
        source_compatibility=BRAKE_COMPATIBILITY, compatibility_reason=BRAKE_REASON,
        reviewed_archived_sources=REVIEWED_BRAKE_SOURCES, reviewed_bridge_sources=REVIEWED_BRAKE_BRIDGES,
        transformation=dict(from_active_actions=9, to_active_actions=10, carrier_size=26, observation_size=636,
            copied="hidden_layers_critic_actor_channels_0_to_8_log_std_0_to_8_observation_stats_exact",
            reset_channel=9, actor_column=0., actor_bias=0., log_std=math.log(.5),
            inactive_channels="original_parameters_retained_effective_exact_zero_mask",
            optimizer="fresh_init_on_new_parameters", rng="fresh_init_learner", seed=c["seed"], counters="fresh_zero"),
        original_bytes_unchanged=True, old_producer_promoted=False, inherited_qualification=False,
        checkpoint_resume=False, initializer_only=True, fresh_physical_admission_required=True,
        teacher_targets=False, external_learning=False, physical_policy_qualification=False)


def _brake_history(original, provenance, digest):
    return dict(stage=policy.FAMILY, teacher_free=True, jobs=[], qualification_history=[],
        trained_geometry_ids=deepcopy(original["curriculum"]["trained_geometry_ids"]),
        data_initializer=dict(kind="explicit_9_to_10_brake_initialization", import_job=provenance["import_job"],
            original_manifest_sha256=provenance["original_manifest_sha256"],
            original_state_sha256=provenance["original_state_sha256"], provenance_sha256=digest,
            transformation=provenance["transformation"], historical_exposure_only=True, inherited_qualification=False))


def _brake_receipt(provenance_sha256, manifest):
    return dict(complete=True, status="BRAKE_INITIALIZED", checkpoint=BRAKE_CHECKPOINT,
        final_checkpoint=BRAKE_CHECKPOINT, provenance_sha256=provenance_sha256,
        contracts=manifest["contracts"], initializer_only=True, checkpoint_resume=False,
        training_gate=False, physical_policy_qualification=False, stats_adaptation=False,
        optimizer_updates=0, physics_steps=0, actor_calls=0, BC_attempts=0,
        learner_counters=dict.fromkeys(("step", "accepted", "rejected", "rollouts", "environment_transitions",
            "simulated_seconds", "bc_attempts", "bc_accepted", "bc_samples"), 0), actual_resources=deepcopy(ZERO))


def _brake_numeric(path, pins, source, original):
    manifest = _numeric(path, pins, original=original)
    # Validate the semantic transformation as well as the full unchanged 41-leaf ABI.
    with np.load(source / "state.npz", allow_pickle=False) as old, np.load(path / "state.npz", allow_pickle=False) as new:
        for i in (*range(9), 29, 30, 31):
            name = f"leaf_{i:04d}"
            expected = old[name].copy()
            if i == 0:
                expected[9] = 0.
            elif i == 1:
                expected[:, 9] = 0.
            elif i == 8:
                expected[9] = np.float32(math.log(.5))
            if not np.array_equal(new[name], expected):
                raise ValueError("Brake initialization did not preserve original parameters/statistics exactly")
        if any(np.any(new[f"leaf_{i:04d}"] != 0) for i in (*range(9, 28), *range(32, 41))):
            raise ValueError("Brake initializer optimizer/counters/BC must be entirely fresh zero")
    return manifest


def initialize_brake(c, budget, output, supervisor):
    """CPU numeric initialization only; no actor calls, learning or physical admission."""
    _authority(supervisor)
    _brake_config(c, supervisor)
    w._request_guard(c)
    budget.check()
    job, output = budget.job, Path(output)
    live = supervisor.get(job["id"])
    if (c != job["config"] or live.get("config") != c or live.get("id") != job["id"]
            or live.get("state") != "running" or live.get("output") != str(output)
            or output != output.resolve() or output != Path(job["output"])
            or output != Path(supervisor.directory) / job["id"]
            or job.get("quota") != ZERO or budget.actual != ZERO
            or not _hash(job.get("authorization_sha256"))
            or job["authorization_sha256"] != supervisor._authorization_sha256
            or live.get("authorization_sha256") != job["authorization_sha256"]):
        raise ValueError("Require current V2 zero-resource POSE_OPT brake initializer job/config/output")
    checked(output, directory=True)
    supervisor.integrity(job)
    source_c = c | dict(controller="task_space")
    source, original = imported_checkpoint(source_c, supervisor)
    if supervisor.get(c["checkpoint_job"])["config"].get("import_key") != "prepare169":
        raise ValueError("Brake initialization requires imported prepare169, never prior41")
    evaluation = _frozen_evaluation(source_c, supervisor, original)
    jax, g = _cpu_learning()
    with jax.default_device(jax.devices("cpu")[0]):
        budget.check()
        old, old_cfg, restored = g.load_checkpoint(source, expected_contracts=original["contracts"])
        if (restored != original or vars(old_cfg) != w._ppo_profile(9)
                or any(int(getattr(old, k)) for k in ("bc_attempts", "bc_accepted", "bc_samples"))):
            raise ValueError("Original CPU restore/config/zero-BC differs from authenticated full learner")
        cfg = g.PPOConfig(**w._ppo_profile(10))
        fresh = g.init_learner(636, seed=c["seed"], config=cfg)
        params = dict(hidden=old.params["hidden"], critic=old.params["critic"],
            actor=dict(w=old.params["actor"]["w"].at[:, 9].set(0.), b=old.params["actor"]["b"].at[9].set(0.)),
            log_std=old.params["log_std"].at[9].set(math.log(.5)))
        learner = fresh._replace(params=params, stats=old.stats, opt_state=g.optimizer(cfg).init(params))
        jax.block_until_ready(learner)
        budget.check()
        if imported_checkpoint(source_c, supervisor) != (source, original):
            raise ValueError("Imported source changed during brake initialization")
        if _frozen_evaluation(source_c, supervisor, original, evaluation["job"]) != evaluation:
            raise ValueError("Frozen evaluation changed during brake initialization")
        supervisor.integrity(job)
        if budget.actual != ZERO:
            raise ValueError("Numeric brake initialization consumed forbidden execution resources")
        provenance = _brake_provenance(job, c, source, original, evaluation)
        w._write(output / "provenance.json", provenance)
        digest = w._sha(output / "provenance.json")
        manifest = g.save_checkpoint(output / BRAKE_CHECKPOINT, learner, config=cfg,
            contracts=_brake().initializer_contract(original["contracts"]), curriculum=_brake_history(original, provenance, digest))
    path = output / BRAKE_CHECKPOINT
    pins = {n: w._sha(path / n) for n in ("manifest.json", "state.npz")}
    if _brake_numeric(path, pins, source, original) != manifest:
        raise ValueError("Saved brake initializer differs from CPU numeric learner")
    budget.check()
    supervisor.integrity(job)
    if budget.actual != ZERO:
        raise ValueError("Numeric brake initialization consumed forbidden execution resources")
    receipt = _brake_receipt(digest, manifest)
    w._write(output / "initializer.json", receipt)
    return receipt


def initialized_brake_checkpoint(c, supervisor, contract=None, purpose="evaluate"):
    """Resolve only a sealed fresh initializer. Native/GPU training gates stay with the caller."""
    _authority(supervisor)
    if (c.get("controller") != "task_space_brake" or c.get("checkpoint") != BRAKE_CHECKPOINT
            or purpose not in ("evaluate", "train")):
        raise ValueError("Require explicit brake10 initializer checkpoint/name/evaluate-or-train purpose")
    job = w._producer(supervisor, c.get("checkpoint_job"), ("pose_opt",),
        ("provenance.json", "initializer.json", BRAKE_CHECKPOINT + "/manifest.json", BRAKE_CHECKPOINT + "/state.npz"))
    _brake_config(job["config"], supervisor)
    if (job.get("authorization_sha256") != supervisor._authorization_sha256 or job.get("quota") != ZERO
            or job.get("details", {}).get("failure_category") == "hard_stop"):
        raise ValueError("Require actual current V2 initializer producer, never old/hard-stopped promotion")
    directory = Path(job["output"])
    provenance = read_json(directory / "provenance.json")
    source_c = job["config"] | dict(controller="task_space")
    source, original = imported_checkpoint(source_c, supervisor)
    evaluation = _frozen_evaluation(source_c, supervisor, original, provenance.get("frozen_evaluation", {}).get("job"))
    if provenance != _brake_provenance(job, job["config"], source, original, evaluation):
        raise ValueError("Brake initializer provenance mismatch")
    path = directory / BRAKE_CHECKPOINT
    pins = {n: job["details"]["files"][BRAKE_CHECKPOINT + "/" + n] for n in ("manifest.json", "state.npz")}
    manifest = _brake_numeric(path, pins, source, original)
    digest = w._sha(directory / "provenance.json")
    receipt = _brake_receipt(digest, manifest)
    result = read_json(directory / "result.json")
    if (read_json(directory / "initializer.json") != receipt or any(result.get(k) != v for k, v in receipt.items())
            or manifest.get("curriculum") != _brake_history(original, provenance, digest)
            or manifest.get("external_cost_totals") is not None
            or contract is not None and manifest["contracts"] != contract):
        raise ValueError("Brake initializer exact contracts/history/zero-resource receipt mismatch")
    return path, manifest


def _stance_source(c, supervisor):
    if (c.get("checkpoint_job") != STANCE_SOURCE or c.get("checkpoint") != BRAKE_CHECKPOINT):
        raise ValueError("Stance initialization requires the exact sealed brake02 initializer")
    return initialized_brake_checkpoint(c | dict(controller="task_space_brake"), supervisor)


def _stance_config(c, supervisor):
    if (c.get("operation") != "initialize_stance" or c.get("controller") != "task_space_stance"
            or c.get("phase") != w._pure().contact.PHYSICAL_PHASE or c.get("mode") != "pose_opt"
            or c != supervisor.validate_config(c)):
        raise ValueError("Require normalized explicit numeric-only V2 initialize_stance config")


def _stance_contract(original):
    result = w._pure().stance.initializer_contract(original["contracts"])
    result["environment"]["contact_numerics"] = w._pure().contact.contact_numerics()
    return result


def _stance_provenance(job, c, source, original):
    return dict(schema="research_stance_initializer_v2", authorization_id=AUTH_ID,
        authorization_sha256=job["authorization_sha256"], initializer_job=job["id"],
        source_initializer_job=STANCE_SOURCE, checkpoint=BRAKE_CHECKPOINT,
        source_manifest_sha256=w._sha(source/"manifest.json"), source_state_sha256=original["state_sha256"],
        source_initializer_provenance_sha256=w._sha(source.parent/"provenance.json"),
        reviewed_bridge_sources=REVIEWED_STANCE_BRIDGES,
        transformation=dict(from_action=original["contracts"]["action"],
            to_action=_stance_contract(original)["action"],
            copied="hidden_critic_first9_neutral10th_inactive_parameters_observation_stats_exact",
            physics=dict(from_contact_numerics=original["contracts"]["environment"].get("contact_numerics",
                    dict(impratio=1, cone="pyramidal", noslip_iterations=0)),
                to_contact_numerics=w._pure().contact.contact_numerics(),
                rationale="Explicit new scientific model and stance controller, not checkpoint resume"),
            optimizer="fresh_init_on_copied_parameters", rng="fresh_init_learner", seed=c["seed"], counters="fresh_zero"),
        original_bytes_unchanged=True, old_producer_promoted=False, inherited_qualification=False,
        checkpoint_resume=False, initializer_only=True, fresh_physical_admission_required=True,
        actor_calls=0, BC_attempts=0, teacher_targets=False, physical_policy_qualification=False)


def _stance_history(original, provenance, digest):
    return dict(stage=policy.FAMILY, teacher_free=True, jobs=[], qualification_history=[],
        trained_geometry_ids=deepcopy(original["curriculum"]["trained_geometry_ids"]),
        data_initializer=dict(kind="explicit_brake02_to_stance_v2_contact100_initialization",
            source_initializer_job=STANCE_SOURCE, source_manifest_sha256=provenance["source_manifest_sha256"],
            source_state_sha256=provenance["source_state_sha256"], provenance_sha256=digest,
            transformation=provenance["transformation"], historical_exposure_only=True, inherited_qualification=False))


def _stance_receipt(digest, manifest):
    return _brake_receipt(digest, manifest) | dict(status="STANCE_INITIALIZED")


def _stance_numeric(path, pins, source, original):
    legacy = deepcopy(original)
    legacy["contracts"]["action"] = dict(id=w.ABI, interface="task_space", size=26,
        active_actions=9, environment_size=9, inactive_carrier="exact_zero")
    legacy["contracts"]["environment"]["controller"] = policy.controller_descriptor()
    target = _stance_contract(original)
    manifest = _numeric(path, pins, original=legacy, target_contract=target)
    with np.load(source/"state.npz", allow_pickle=False) as old, np.load(path/"state.npz", allow_pickle=False) as new:
        if any(not np.array_equal(new[f"leaf_{i:04d}"], old[f"leaf_{i:04d}"]) for i in (*range(9), 29, 30, 31)):
            raise ValueError("Stance initializer must preserve all parameters and statistics exactly")
        if any(np.any(new[f"leaf_{i:04d}"] != 0) for i in (*range(9, 28), *range(32, 41))):
            raise ValueError("Stance optimizer/counters/BC must be fresh zero")
    return manifest


def initialize_stance(c, budget, output, supervisor):
    """CPU-only numeric copy across explicit action/physics contracts, no execution."""
    _authority(supervisor)
    _stance_config(c, supervisor)
    w._request_guard(c)
    budget.check()
    w._own_jobs(supervisor)
    job, output = budget.job, Path(output)
    live = supervisor.get(job["id"])
    if (c != job["config"] or live.get("config") != c or live.get("state") != "running"
            or output != output.resolve() or output != Path(job["output"])
            or output != Path(supervisor.directory)/job["id"] or live.get("output") != str(output)
            or job.get("quota") != ZERO or budget.actual != ZERO
            or job.get("authorization_sha256") != supervisor._authorization_sha256
            or live.get("authorization_sha256") != job["authorization_sha256"]):
        raise ValueError("Require current V2 zero-resource POSE_OPT stance initializer job")
    checked(output, directory=True)
    supervisor.integrity(job)
    source, original = _stance_source(c, supervisor)
    jax, g = _cpu_learning()
    with jax.default_device(jax.devices("cpu")[0]):
        old, cfg, restored = g.load_checkpoint(source, expected_contracts=original["contracts"])
        if restored != original or vars(cfg) != w._ppo_profile(10):
            raise ValueError("Stance source CPU restore differs from authenticated brake initializer")
        fresh = g.init_learner(636, seed=c["seed"], config=cfg)
        learner = fresh._replace(params=old.params, stats=old.stats, opt_state=g.optimizer(cfg).init(old.params))
        jax.block_until_ready(learner)
        if _stance_source(c, supervisor) != (source, original):
            raise ValueError("Brake source changed during stance initialization")
        budget.check()
        supervisor.integrity(job)
        if budget.actual != ZERO:
            raise ValueError("Stance initialization consumed forbidden execution resources")
        provenance = _stance_provenance(job, c, source, original)
        w._write(output/"provenance.json", provenance)
        digest = w._sha(output/"provenance.json")
        manifest = g.save_checkpoint(output/BRAKE_CHECKPOINT, learner, config=cfg,
            contracts=_stance_contract(original),
            curriculum=_stance_history(original, provenance, digest))
    path = output/BRAKE_CHECKPOINT
    if _stance_numeric(path, {n: w._sha(path/n) for n in ("manifest.json", "state.npz")}, source, original) != manifest:
        raise ValueError("Saved stance initializer differs from CPU numeric learner")
    receipt = _stance_receipt(digest, manifest)
    w._write(output/"initializer.json", receipt)
    budget.check()
    supervisor.integrity(job)
    return receipt


def initialized_stance_checkpoint(c, supervisor, contract=None, purpose="evaluate"):
    """Resolve a sealed new stance producer; fresh physical admission stays with caller."""
    _authority(supervisor)
    w._own_jobs(supervisor)
    if (c.get("controller") != "task_space_stance" or c.get("phase") != w._pure().contact.PHYSICAL_PHASE
            or c.get("checkpoint") != BRAKE_CHECKPOINT or purpose not in ("train", "evaluate")):
        raise ValueError("Require explicit stance initializer name/phase/evaluate-or-train purpose")
    job = w._producer(supervisor, c.get("checkpoint_job"), ("pose_opt",),
        ("provenance.json", "initializer.json", BRAKE_CHECKPOINT+"/manifest.json", BRAKE_CHECKPOINT+"/state.npz"))
    _stance_config(job["config"], supervisor)
    if (job.get("authorization_sha256") != supervisor._authorization_sha256 or job.get("quota") != ZERO
            or job.get("details", {}).get("failure_category") == "hard_stop"):
        raise ValueError("Require current sealed zero-resource stance initializer")
    source, original = _stance_source(job["config"], supervisor)
    directory, path = Path(job["output"]), Path(job["output"])/BRAKE_CHECKPOINT
    provenance = _stance_provenance(job, job["config"], source, original)
    if w._read(directory/"provenance.json") != provenance:
        raise ValueError("Stance initializer provenance mismatch")
    pins = {n: job["details"]["files"][BRAKE_CHECKPOINT+"/"+n] for n in ("manifest.json", "state.npz")}
    manifest = _stance_numeric(path, pins, source, original)
    digest = w._sha(directory/"provenance.json")
    receipt = _stance_receipt(digest, manifest)
    result = w._read(directory/"result.json")
    if (w._read(directory/"initializer.json") != receipt or any(result.get(k) != v for k, v in receipt.items())
            or manifest.get("curriculum") != _stance_history(original, provenance, digest)
            or manifest.get("external_cost_totals") is not None or contract is not None and manifest["contracts"] != contract):
        raise ValueError("Stance initializer exact contracts/history/zero-resource receipt mismatch")
    return path, manifest


def _value_config(c, supervisor):
    if (c.get("operation") != "initialize_value" or c.get("controller") != "task_space_stance"
            or c.get("phase") != w._pure().contact.PHYSICAL_PHASE or c.get("mode") != "pose_opt"
            or c.get("checkpoint_job") != VALUE_SOURCE or c.get("checkpoint") != VALUE_SOURCE_CHECKPOINT
            or c != supervisor.validate_config(c)):
        raise ValueError("Require normalized explicit numeric-only V2 initialize_value config")


def _value_source(c, supervisor, budget=None):
    """Authenticate old numeric data explicitly, never resolve it as a v3 resume."""
    _authority(supervisor)
    w._own_jobs(supervisor)
    if c.get("checkpoint_job") != VALUE_SOURCE or c.get("checkpoint") != VALUE_SOURCE_CHECKPOINT:
        raise ValueError("Value initialization requires only the exact sealed stance94 source")
    job = w._producer(supervisor, VALUE_SOURCE, ("gpu_train",), tuple(VALUE_SOURCE_PINS))
    directory, name = Path(job["output"]), VALUE_SOURCE_CHECKPOINT
    for artifact, digest in VALUE_SOURCE_PINS.items():
        _pinned(directory/artifact, digest)
    request, result = (w._read(directory/n) for n in ("request.json", "result.json"))
    if (any(job.get(k) != request.get(k) for k in ("id", "output", "config", "sources", "fingerprint", "authorization_sha256"))
            or job.get("authorization_sha256") != supervisor._authorization_sha256
            or job.get("details", {}).get("failure_category") == "hard_stop"
            or job["config"].get("operation") != "train" or job["config"].get("controller") != "task_space_stance"
            or job["config"].get("phase") != w._pure().contact.PHYSICAL_PHASE
            or result.get("final_checkpoint") != name or result.get("completed_updates") != 94
            or result.get("RL_transitions") != 12032 or result.get("teacher_targets") is not False
            or result.get("imitation") is not False or result.get("BC_attempts") != 0):
        raise ValueError("Stance94 source job/config/exposure/teacher-free seals differ")
    for n, sha in w._physical_sources().items():
        if (job["sources"].get(n) != sha and n != "scripts/contact_task_worker.py"
                and not (sha == REVIEWED_REWARD_BRIDGES.get(n)
                    and job["sources"].get(n) == REVIEWED_STANCE_BRIDGES.get(n))
                and not (n in REVIEWED_TARGET_BRIDGES and sha == REVIEWED_TARGET_BRIDGES[n]
                    and job["sources"].get(n) == REVIEWED_STANCE_BRIDGES.get(n))
                and not (n in REVIEWED_NATIVE_TARGET_BRIDGES and sha == REVIEWED_NATIVE_TARGET_BRIDGES[n]
                    and job["sources"].get(n) == REVIEWED_STANCE_BRIDGES.get(n))
                and not (n in REVIEWED_GAUSSIAN_TARGET_BRIDGES and sha == REVIEWED_GAUSSIAN_TARGET_BRIDGES[n]
                    and job["sources"].get(n) == REVIEWED_STANCE_BRIDGES.get(n))
                and not (n in REVIEWED_PROGRESSION_BRIDGES and sha == REVIEWED_PROGRESSION_BRIDGES[n]
                    and job["sources"].get(n) == REVIEWED_STANCE_BRIDGES.get(n, REVIEWED_PROGRESSION_SOURCES.get(n)))
                and not (n in REVIEWED_REACH_TRACKING_BRIDGES and sha == REVIEWED_REACH_TRACKING_BRIDGES[n]
                    and job["sources"].get(n) == REVIEWED_STANCE_BRIDGES.get(n, REVIEWED_PROGRESSION_SOURCES.get(n)))
                and not (n in REVIEWED_REACH_CLEARANCE_BRIDGES and sha == REVIEWED_REACH_CLEARANCE_BRIDGES[n]
                    and job["sources"].get(n) == REVIEWED_STANCE_BRIDGES.get(n, REVIEWED_PROGRESSION_SOURCES.get(n)))
                and not (n in REVIEWED_REACH20_BRIDGES and sha == REVIEWED_REACH20_BRIDGES[n]
                    and job["sources"].get(n) == REVIEWED_STANCE_BRIDGES.get(n, REVIEWED_PROGRESSION_SOURCES.get(n)))
                and not (n in REVIEWED_POSTSTOP_OBSERVATION_BRIDGES and sha == REVIEWED_POSTSTOP_OBSERVATION_BRIDGES[n]
                    and job["sources"].get(n) == REVIEWED_STANCE_BRIDGES.get(n, REVIEWED_PROGRESSION_SOURCES.get(n)))):
            raise ValueError("Stance94 nonowner source differs from exact reviewed reward epoch")
    _archive(directory/"source.zip", job["sources"], budget or w.SimpleNamespace(check=lambda: None))
    path = directory/name
    original = w._read(path/"manifest.json")
    # Reuse the unchanged legacy contract validator, then require the exact old
    # stance/contact100 extension, not merely the ten-action numeric shapes.
    legacy = deepcopy(original)
    legacy["contracts"]["action"] = dict(id=w.ABI, interface="task_space", size=26,
        active_actions=9, environment_size=9, inactive_carrier="exact_zero")
    legacy["contracts"]["environment"]["controller"] = policy.controller_descriptor()
    legacy["contracts"]["environment"].pop("contact_numerics", None)
    pins = {n: VALUE_SOURCE_PINS[name+"/"+n] for n in ("manifest.json", "state.npz")}
    manifest = _numeric(path, pins, original=legacy, target_contract=_stance_contract(legacy))
    if (result.get("contracts") != manifest["contracts"] or manifest["curriculum"].get("jobs") != [VALUE_SOURCE]
            or manifest.get("external_cost_totals") != result["actual_resources"]
            or result["actual_resources"]["policy_decisions"] != 12032):
        raise ValueError("Stance94 exact old contracts/curriculum/exposure mismatch")
    return path, manifest


def _value_contract(original):
    result = deepcopy(original["contracts"])
    if result["environment"]["reward_spec"] != w._pure().reward.raw_spec():
        raise ValueError("Value initialization requires exact raw v2 reward units")
    result["environment"]["reward_spec"] = w._pure().reward.scaled_spec()
    return result


def _value_provenance(job, c, original):
    return dict(schema="research_value_initializer_v3", authorization_id=AUTH_ID,
        authorization_sha256=job["authorization_sha256"], initializer_job=job["id"],
        source_job=VALUE_SOURCE, source_checkpoint=VALUE_SOURCE_CHECKPOINT,
        source_pins=VALUE_SOURCE_PINS, reviewed_bridge_sources=REVIEWED_REWARD_BRIDGES,
        source_curriculum=deepcopy(original["curriculum"]),
        historical_learning_exposure=dict(source_RL_transitions=12032,
            source_external_cost_totals=deepcopy(original["external_cost_totals"]),
            excludes_later_stance158=True, earlier_lineage="source_curriculum_data_only"),
        transformation=dict(copied="all_hidden_actor_log_std_observation_stats_exact",
            critic_weight_and_bias_scale=w._pure().reward.SCALE,
            from_reward_spec=original["contracts"]["environment"]["reward_spec"],
            to_reward_spec=_value_contract(original)["environment"]["reward_spec"],
            optimizer="fresh_init_on_transformed_parameters", rng="fresh_init_learner", seed=c["seed"], counters="fresh_zero"),
        original_bytes_unchanged=True, old_producer_promoted=False, inherited_qualification=False,
        checkpoint_resume=False, initializer_only=True, fresh_physical_admission_required=True,
        actor_calls=0, BC_attempts=0, teacher_targets=False, physical_policy_qualification=False)


def _value_history(original, provenance, digest):
    return dict(stage=policy.FAMILY, teacher_free=True, jobs=[], qualification_history=[],
        trained_geometry_ids=deepcopy(original["curriculum"]["trained_geometry_ids"]),
        data_initializer=dict(kind="explicit_stance94_reward_v3_value_initialization",
            source_job=VALUE_SOURCE, source_checkpoint=VALUE_SOURCE_CHECKPOINT, provenance_sha256=digest,
            source_curriculum=deepcopy(original["curriculum"]),
            historical_learning_exposure=provenance["historical_learning_exposure"],
            transformation=provenance["transformation"], historical_exposure_only=True, inherited_qualification=False))


def _value_numeric(path, pins, source, original):
    legacy = deepcopy(original)
    legacy["contracts"]["action"] = dict(id=w.ABI, interface="task_space", size=26,
        active_actions=9, environment_size=9, inactive_carrier="exact_zero")
    legacy["contracts"]["environment"]["controller"] = policy.controller_descriptor()
    legacy["contracts"]["environment"].pop("contact_numerics", None)
    manifest = _numeric(path, pins, original=legacy, target_contract=_value_contract(original))
    with np.load(source/"state.npz", allow_pickle=False) as old, np.load(path/"state.npz", allow_pickle=False) as new:
        for i in (*range(9), 29, 30, 31):
            key = f"leaf_{i:04d}"
            expected = old[key]*np.float32(w._pure().reward.SCALE) if i in (2, 3) else old[key]
            if not np.array_equal(new[key], expected):
                raise ValueError("Value initializer must copy actor/hidden/stats exactly and scale only critic w,b")
        if any(np.any(new[f"leaf_{i:04d}"] != 0) for i in (*range(9, 28), *range(32, 41))):
            raise ValueError("Value initializer optimizer/counters/BC must be fresh zero")
    return manifest


def initialize_value(c, budget, output, supervisor):
    """CPU numeric-only change of value units; no inference, BC or physics."""
    _authority(supervisor)
    _value_config(c, supervisor)
    w._request_guard(c)
    budget.check()
    job, output = budget.job, Path(output)
    live = supervisor.get(job["id"])
    if (c != job["config"] or live.get("config") != c or live.get("id") != job["id"] or live.get("state") != "running"
            or output != output.resolve() or output != Path(job["output"])
            or output != Path(supervisor.directory)/job["id"] or live.get("output") != str(output)
            or job.get("quota") != ZERO or budget.actual != ZERO
            or not _hash(job.get("authorization_sha256")) or job["authorization_sha256"] != supervisor._authorization_sha256
            or live.get("authorization_sha256") != job["authorization_sha256"]):
        raise ValueError("Require current V2 zero-resource POSE_OPT value initializer job")
    checked(output, directory=True)
    supervisor.integrity(job)
    source, original = _value_source(c, supervisor, budget)
    jax, g = _cpu_learning()
    with jax.default_device(jax.devices("cpu")[0]):
        old, cfg, restored = g.load_checkpoint(source, expected_contracts=original["contracts"])
        if (restored != original or vars(cfg) != w._ppo_profile(10)
                or any(int(getattr(old, k)) for k in ("bc_attempts", "bc_accepted", "bc_samples"))):
            raise ValueError("Stance94 CPU restore/config/zero-BC differs from authenticated numeric data")
        fresh = g.init_learner(636, seed=c["seed"], config=cfg)
        params = dict(old.params, critic={k: v*w._pure().reward.SCALE for k, v in old.params["critic"].items()})
        learner = fresh._replace(params=params, stats=old.stats, opt_state=g.optimizer(cfg).init(params))
        jax.block_until_ready(learner)
        if _value_source(c, supervisor, budget) != (source, original):
            raise ValueError("Stance94 source changed during value initialization")
        budget.check()
        supervisor.integrity(job)
        if budget.actual != ZERO:
            raise ValueError("Value initialization consumed forbidden execution resources")
        provenance = _value_provenance(job, c, original)
        w._write(output/"provenance.json", provenance)
        digest = w._sha(output/"provenance.json")
        manifest = g.save_checkpoint(output/BRAKE_CHECKPOINT, learner, config=cfg,
            contracts=_value_contract(original), curriculum=_value_history(original, provenance, digest))
    path = output/BRAKE_CHECKPOINT
    if _value_numeric(path, {n: w._sha(path/n) for n in ("manifest.json", "state.npz")}, source, original) != manifest:
        raise ValueError("Saved value initializer differs from CPU numeric learner")
    receipt = _brake_receipt(digest, manifest) | dict(status="VALUE_INITIALIZED")
    w._write(output/"initializer.json", receipt)
    budget.check()
    supervisor.integrity(job)
    if budget.actual != ZERO:
        raise ValueError("Value initialization consumed forbidden execution resources")
    return receipt


def initialized_value_checkpoint(c, supervisor, contract=None, purpose="evaluate"):
    """Resolve only sealed v3 numeric initialization; caller still owns all gates."""
    _authority(supervisor)
    w._own_jobs(supervisor)
    if (c.get("controller") != "task_space_stance" or c.get("phase") != w._pure().contact.PHYSICAL_PHASE
            or c.get("checkpoint") != BRAKE_CHECKPOINT or purpose not in ("train", "evaluate")):
        raise ValueError("Require explicit value initializer name/controller/phase/train-or-evaluate purpose")
    job = w._producer(supervisor, c.get("checkpoint_job"), ("pose_opt",),
        ("provenance.json", "initializer.json", BRAKE_CHECKPOINT+"/manifest.json", BRAKE_CHECKPOINT+"/state.npz"))
    _value_config(job["config"], supervisor)
    if (job.get("authorization_sha256") != supervisor._authorization_sha256 or job.get("quota") != ZERO
            or job.get("details", {}).get("failure_category") == "hard_stop"):
        raise ValueError("Require current sealed zero-resource value initializer")
    source, original = _value_source(job["config"], supervisor)
    directory, path = Path(job["output"]), Path(job["output"])/BRAKE_CHECKPOINT
    provenance = _value_provenance(job, job["config"], original)
    if w._read(directory/"provenance.json") != provenance:
        raise ValueError("Value initializer provenance mismatch")
    pins = {n: job["details"]["files"][BRAKE_CHECKPOINT+"/"+n] for n in ("manifest.json", "state.npz")}
    manifest = _value_numeric(path, pins, source, original)
    digest = w._sha(directory/"provenance.json")
    receipt = _brake_receipt(digest, manifest) | dict(status="VALUE_INITIALIZED")
    result = w._read(directory/"result.json")
    if (w._read(directory/"initializer.json") != receipt or any(result.get(k) != v for k, v in receipt.items())
            or manifest.get("curriculum") != _value_history(original, provenance, digest)
            or manifest.get("external_cost_totals") is not None
            or contract is not None and manifest["contracts"] != contract):
        raise ValueError("Value initializer exact contracts/history/zero-resource receipt mismatch")
    return path, manifest


def _target_config(c, supervisor):
    if (c.get("operation") != "initialize_target" or c.get("controller") != w._pure().stance.TARGET_MODE
            or c.get("phase") != w._pure().contact.PHYSICAL_PHASE or c.get("mode") != "pose_opt"
            or c.get("checkpoint_job") != TARGET_SOURCE or c.get("checkpoint") != BRAKE_CHECKPOINT
            or c != supervisor.validate_config(c)):
        raise ValueError("Require normalized zero-work initialize_target from sealed value78")


def _target_source(c, supervisor):
    if c.get("checkpoint_job") != TARGET_SOURCE or c.get("checkpoint") != BRAKE_CHECKPOINT:
        raise ValueError("Target initialization requires only sealed value78/checkpoint0")
    source, original = initialized_value_checkpoint(c | dict(controller=w._pure().stance.MODE), supervisor)
    for artifact, digest in TARGET_SOURCE_PINS.items():
        _pinned(source.parent/artifact, digest)
    if (original["contracts"]["environment"]["reward_spec"] != w._pure().reward.scaled_spec()
            or original["contracts"]["environment"]["contact_numerics"] != w._pure().contact.contact_numerics()):
        raise ValueError("Target source must retain exact reward v3/contact100 contracts")
    return source, original


def _target_contract(original):
    return w._pure().stance.initializer_contract(original["contracts"], mode=w._pure().stance.TARGET_MODE)


def _target_provenance(job, c, source, original):
    return dict(schema="research_target_initializer_v1", authorization_id=AUTH_ID,
        authorization_sha256=job["authorization_sha256"], initializer_job=job["id"],
        source_initializer_job=TARGET_SOURCE, checkpoint=BRAKE_CHECKPOINT, source_pins=TARGET_SOURCE_PINS,
        source_manifest_sha256=w._sha(source/"manifest.json"), source_state_sha256=original["state_sha256"],
        source_initializer_provenance_sha256=w._sha(source.parent/"provenance.json"),
        reviewed_bridge_sources=REVIEWED_TARGET_BRIDGES,
        source_curriculum=deepcopy(original["curriculum"]),
        transformation=dict(from_action=original["contracts"]["action"], to_action=_target_contract(original)["action"],
            copied="hidden_already_scaled_critic_all_other_actor_columns_log_std_observation_stats_exact",
            reset_channel=7, actor_column=0., actor_bias=0., log_std=math.log(.5),
            channel_semantics="untrained_new_absolute_support_target_not_old_trained_channel_reuse",
            neutral_raw_mean=0., neutral_target_fraction=.5, neutral_is_hold=False,
            optimizer="fresh_init_on_transformed_parameters", rng="fresh_init_learner", seed=c["seed"], counters="fresh_zero"),
        original_bytes_unchanged=True, old_producer_promoted=False, inherited_qualification=False,
        checkpoint_resume=False, initializer_only=True, fresh_physical_admission_required=True,
        pretraining_baseline_evaluation_required=True, actor_calls=0, BC_attempts=0,
        teacher_targets=False, physical_policy_qualification=False)


def _target_history(original, provenance, digest):
    return dict(stage=policy.FAMILY, teacher_free=True, jobs=[], qualification_history=[],
        trained_geometry_ids=deepcopy(original["curriculum"]["trained_geometry_ids"]),
        data_initializer=dict(kind="explicit_value78_support_target_initialization",
            source_initializer_job=TARGET_SOURCE, provenance_sha256=digest,
            source_curriculum=deepcopy(original["curriculum"]), transformation=provenance["transformation"],
            historical_exposure_only=True, inherited_qualification=False))


def _target_numeric(path, pins, source, original):
    legacy = deepcopy(original)
    legacy["contracts"]["action"] = dict(id=w.ABI, interface="task_space", size=26,
        active_actions=9, environment_size=9, inactive_carrier="exact_zero")
    legacy["contracts"]["environment"]["controller"] = policy.controller_descriptor()
    legacy["contracts"]["environment"].pop("contact_numerics", None)
    legacy["contracts"]["environment"]["reward_spec"] = w._pure().reward.raw_spec()
    manifest = _numeric(path, pins, original=legacy, target_contract=_target_contract(original))
    with np.load(source/"state.npz", allow_pickle=False) as old, np.load(path/"state.npz", allow_pickle=False) as new:
        for i in (*range(9), 29, 30, 31):
            key = f"leaf_{i:04d}"
            expected = old[key].copy()
            if i == 0:
                expected[7] = 0.
            elif i == 1:
                expected[:, 7] = 0.
            elif i == 8:
                expected[7] = np.float32(math.log(.5))
            if not np.array_equal(new[key], expected):
                raise ValueError("Target initializer must reset only actor channel7 and copy critic/stats exactly")
        if any(np.any(new[f"leaf_{i:04d}"] != 0) for i in (*range(9, 28), *range(32, 41))):
            raise ValueError("Target optimizer/counters/BC must be fresh zero")
    return manifest


def initialize_target(c, budget, output, supervisor):
    """CPU-only numeric semantics reset, no inference, BC, physics or qualification."""
    _authority(supervisor)
    _target_config(c, supervisor)
    w._request_guard(c)
    budget.check()
    job, output = budget.job, Path(output)
    live = supervisor.get(job["id"])
    if (c != job["config"] or live.get("config") != c or live.get("id") != job["id"] or live.get("state") != "running"
            or output != output.resolve() or output != Path(job["output"])
            or output != Path(supervisor.directory)/job["id"] or live.get("output") != str(output)
            or job.get("quota") != ZERO or budget.actual != ZERO
            or not _hash(job.get("authorization_sha256")) or job["authorization_sha256"] != supervisor._authorization_sha256
            or live.get("authorization_sha256") != job["authorization_sha256"]):
        raise ValueError("Require current V2 zero-resource POSE_OPT target initializer job")
    checked(output, directory=True)
    supervisor.integrity(job)
    source, original = _target_source(c, supervisor)
    jax, g = _cpu_learning()
    with jax.default_device(jax.devices("cpu")[0]):
        old, cfg, restored = g.load_checkpoint(source, expected_contracts=original["contracts"])
        if (restored != original or vars(cfg) != w._ppo_profile(10)
                or any(int(getattr(old, k)) for k in ("bc_attempts", "bc_accepted", "bc_samples"))):
            raise ValueError("Value78 CPU restore/config/zero-BC differs from authenticated numeric data")
        fresh = g.init_learner(636, seed=c["seed"], config=cfg)
        params = dict(old.params,
            actor=dict(w=old.params["actor"]["w"].at[:, 7].set(0.), b=old.params["actor"]["b"].at[7].set(0.)),
            log_std=old.params["log_std"].at[7].set(math.log(.5)))
        learner = fresh._replace(params=params, stats=old.stats, opt_state=g.optimizer(cfg).init(params))
        jax.block_until_ready(learner)
        if _target_source(c, supervisor) != (source, original):
            raise ValueError("Value78 source changed during target initialization")
        budget.check()
        supervisor.integrity(job)
        if budget.actual != ZERO:
            raise ValueError("Target initialization consumed forbidden execution resources")
        provenance = _target_provenance(job, c, source, original)
        w._write(output/"provenance.json", provenance)
        digest = w._sha(output/"provenance.json")
        manifest = g.save_checkpoint(output/BRAKE_CHECKPOINT, learner, config=cfg,
            contracts=_target_contract(original), curriculum=_target_history(original, provenance, digest))
    path = output/BRAKE_CHECKPOINT
    if _target_numeric(path, {n: w._sha(path/n) for n in ("manifest.json", "state.npz")}, source, original) != manifest:
        raise ValueError("Saved target initializer differs from CPU numeric learner")
    receipt = _brake_receipt(digest, manifest) | dict(status="TARGET_INITIALIZED",
        pretraining_baseline_evaluation_required=True, untrained_channel=7, neutral_target_fraction=.5)
    w._write(output/"initializer.json", receipt)
    budget.check()
    supervisor.integrity(job)
    if budget.actual != ZERO:
        raise ValueError("Target initialization consumed forbidden execution resources")
    return receipt


def initialized_target_checkpoint(c, supervisor, contract=None, purpose="evaluate"):
    """Sealed initializer only; fresh Native/GPU admission remains with the caller."""
    _authority(supervisor)
    w._own_jobs(supervisor)
    if (c.get("controller") != w._pure().stance.TARGET_MODE or c.get("phase") != w._pure().contact.PHYSICAL_PHASE
            or c.get("checkpoint") != BRAKE_CHECKPOINT or purpose not in ("train", "evaluate")):
        raise ValueError("Require explicit target initializer name/controller/phase/train-or-evaluate purpose")
    job = w._producer(supervisor, c.get("checkpoint_job"), ("pose_opt",),
        ("provenance.json", "initializer.json", BRAKE_CHECKPOINT+"/manifest.json", BRAKE_CHECKPOINT+"/state.npz"))
    _target_config(job["config"], supervisor)
    if (job.get("authorization_sha256") != supervisor._authorization_sha256 or job.get("quota") != ZERO
            or job.get("details", {}).get("failure_category") == "hard_stop"):
        raise ValueError("Require current sealed zero-resource target initializer")
    source, original = _target_source(job["config"], supervisor)
    directory, path = Path(job["output"]), Path(job["output"])/BRAKE_CHECKPOINT
    provenance = _target_provenance(job, job["config"], source, original)
    if w._read(directory/"provenance.json") != provenance:
        raise ValueError("Target initializer provenance mismatch")
    pins = {n: job["details"]["files"][BRAKE_CHECKPOINT+"/"+n] for n in ("manifest.json", "state.npz")}
    manifest = _target_numeric(path, pins, source, original)
    digest = w._sha(directory/"provenance.json")
    receipt = _brake_receipt(digest, manifest) | dict(status="TARGET_INITIALIZED",
        pretraining_baseline_evaluation_required=True, untrained_channel=7, neutral_target_fraction=.5)
    result = w._read(directory/"result.json")
    if (w._read(directory/"initializer.json") != receipt or any(result.get(k) != v for k, v in receipt.items())
            or manifest.get("curriculum") != _target_history(original, provenance, digest)
            or manifest.get("external_cost_totals") is not None
            or contract is not None and manifest["contracts"] != contract):
        raise ValueError("Target initializer exact contracts/history/zero-resource receipt mismatch")
    if purpose == "train":
        evaluated = False
        current = w._physical_sources()
        for candidate in w._own_jobs(supervisor):
            ec = candidate["config"]
            if (candidate["state"] != "succeeded" or ec.get("operation") != "evaluate"
                    or ec.get("controller") != c["controller"] or ec.get("phase") != c["phase"]
                    or ec.get("checkpoint_job") != job["id"] or ec.get("checkpoint") != BRAKE_CHECKPOINT
                    or candidate.get("authorization_sha256") != supervisor._authorization_sha256
                    or candidate.get("details", {}).get("failure_category") == "hard_stop"
                    or any(candidate["sources"].get(n) != sha for n, sha in current.items())):
                continue
            sealed = w._producer(supervisor, candidate["id"], ("gpu_eval",), ("evaluation.json",))
            report = w._read(Path(sealed["output"])/"evaluation.json")
            evaluated |= (report.get("schema") == "contact_task_evaluation_v1" and report.get("complete") is True
                and report.get("catalog_complete") is True and report.get("stats_adaptation") is False
                and report.get("optimizer_updates") == 0 and report.get("contracts") == manifest["contracts"]
                and report.get("frozen_checkpoint") == dict(job=job["id"], artifact=BRAKE_CHECKPOINT,
                    sha256=manifest["state_sha256"]))
        if not evaluated:
            raise ValueError("Target training requires complete current-epoch frozen initializer baseline evaluation first")
    return path, manifest
