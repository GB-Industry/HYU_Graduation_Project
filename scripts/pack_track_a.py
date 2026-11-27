#!/usr/bin/env python3
"""Build or verify a deterministic, relocatable Track A bundle (stdlib only)."""
import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "track_a_package_manifest.json"
SCHEMA = "track_a_package_v1"
LOCAL = "outputs/track-a-local-v1"
OLD = "outputs/macro2-research-mode-v2"
DEPLOY = "deploy/track_a"
LAYOUT = "configs/macro2_contact_task_layouts_v1.json"
DRIVER = "scripts/run_track_a_cloud.py"
SOURCE_NOTE = "Current allowlisted working-tree bytes, not an archive of the producing revision."
DIGEST = re.compile(r"[0-9a-f]{64}\Z")
REVISION = re.compile(r"[0-9a-f]{40}\Z")
SAFE_PATH = re.compile(r"[a-zA-Z0-9_.-]+(?:/[a-zA-Z0-9_.-]+)*\Z")
CONFIG_NAME = re.compile(r"configs/track_a_cloud[a-zA-Z0-9_-]*\.json\Z")
MODULE_NAME = re.compile(r"src/boulder_v1/[a-zA-Z0-9_]+\.py\Z")
FORBIDDEN_NAME = re.compile(r"(?:credential|secret|token|passwd|password|private[_-]?key|api[_-]?key)", re.I)
SECRET_BYTES = re.compile(
    rb"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----|"
    rb"(?:AKIA|ASIA)[A-Z0-9]{16}\b|gh[pousr]_[A-Za-z0-9]{30,}|"
    rb"github_pat_[A-Za-z0-9_]{30,}|\b[a-z]+://[^\s/@:]+:[^\s/@]+@|"
    rb"[\"'](?:[\w-]*(?:api[_-]?(?:key|token)|access[_-]?token|password|credentials?|secret|private[_-]?key))[\"']\s*:\s*[\"'][^\"']+",
    re.I,
)

CHECKPOINTS = {
    "nn32": (f"{OLD}/9b0307fc56c54b3aafb95a1c0d154d72/checkpoint-0000000032",
             "8fd3b1ed4c4bf64a39bb3bbc567d295495c26406cf039c4951b7789ed7d72c7f",
             "86b9d99a35c39a56b2690fc20d380487b311e7b1ae144407e248a2deceaa97df"),
    "reach20_00": (f"{OLD}/2755c3f2b5ea4994926d178eeefccdcf/checkpoint-0000000000",
                   "e410a9cefeb01eda4bb5582e968afa8ab52e866e4fdde49e3543d5728b380079",
                   "c8460a1de900a771688d3240330b2d22369aec1299d251e2861c46fe3e7a59a6"),
    "staged20": (f"{LOCAL}/20261124T100754Z-2c0bc45705d0/checkpoint-0000000020",
                 "3b4771c38faf47154b405a3cb59b45b2617610d5afec04d826a25f6553f00c45",
                 "79e27813192bdd9785c20ed9e4e39da27ceef83d6c46310a63cec5dbe97d79b9"),
}
BANKS = {
    "anchor": (f"{OLD}/cd859f6df1bc4e8dbe2f6d046daa54b7/bank.json",
               "cb878f9e20723123d828fb6d7e5787297bda414ad7a28ff8cf4445fd6c9ad896"),
    "lateral": (f"{OLD}/6d59e0d1c8094348a0c931b10e041a66/bank.json",
                "c32f4ead0d083544a4f26a41887dac5b49421793391a75214dbec44a6ce28a89"),
    "validation": (f"{OLD}/de864bba32204cef9d3f5ec120c292e6/bank.json",
                   "12f7da1361c4c64c17713c447ee66f67adfe0c7a6d440387e467f86abc3a3d74"),
    "heldout": (f"{LOCAL}/20261124T125532Z-79e87b336f73/bank.json",
                "5a21d72767a6602b8670ab84ad93837d3489c98530acbdb1cda54583a8cee17d"),
    "foundation": ("outputs/macro2-natural-rest-v1/fdbe6b3ed7284014ad9371d9250c0781/bank.json",
                   "29e7ffa0271a312c541961a762669f7fd356fa5855286da7e96b204b8fa0dab3"),
    "sole_probe_original": (f"{OLD}/6d5ec43f78c1483a843f015e76df2457/bank.json",
                            "0ff8889d47b4a06826be1b51515288393aab7b72b5d0958bc1d75a9e19214383"),
}
RELEASE_SEEDS = (1103, 2207, 3301, 4409, 5501)
DEV_SEEDS = (9929, 10459, 12547)
TEST_SEEDS = (13513, 14621, 15727)
EVALUATIONS = {
    "release_anchor": ("20261120T025500Z-c53416929b9d", "nn32", "anchor",
                       ("positive", "zero", "mean")
                       + tuple(f"{m}-1.0-{s}" for m in ("gaussian", "random") for s in RELEASE_SEEDS)
                       + tuple(f"gaussian-{scale}-{s}" for scale in (.5, 1.5) for s in RELEASE_SEEDS[:3])
                       + tuple(f"{m}-{s}" for m in ("grip-only", "mean-grip") for s in RELEASE_SEEDS[:3])),
    "reach20_00_anchor": ("20261120T040703Z-6a9da38103e4", "reach20_00", "anchor",
                          ("positive", "zero", "mean", "gaussian", "random")),
    "staged20_selection": ("20261124T100754Z-2c0bc45705d0", "staged20", "anchor",
                           ("frozen-mean", "frozen-gaussian-1103", "frozen-gaussian-7717", "frozen-gaussian-8819")),
    "staged20_anchor": ("20261124T121622Z-ad22954d7ed7", "staged20", "anchor",
                        tuple(f"{m}-{s}" for m in ("gaussian", "random") for s in DEV_SEEDS)),
    "staged20_lateral": ("20261124T115520Z-7b40a394865f", "staged20", "lateral",
                         tuple(f"{m}-{s}" for m in ("gaussian", "random") for s in DEV_SEEDS)),
    "staged20_validation": ("20261124T123402Z-db0e17878489", "staged20", "validation",
                            tuple(f"{m}-{s}" for m in ("gaussian", "random") for s in DEV_SEEDS)),
    "heldout_controls": ("20261124T125544Z-db50df9a5aef", "reach20_00", "heldout", ("positive", "zero")),
    "staged20_heldout": ("20261124T130522Z-bfae0c0e961f", "staged20", "heldout",
                         tuple(f"{m}-{s}" for m in ("gaussian", "random") for s in TEST_SEEDS)),
}
STATIC_SOURCE = frozenset({
    DRIVER, "scripts/pack_track_a.py", "scripts/train_track_a.py", "scripts/profile_track_a_rollout.py",
    "scripts/benchmark_track_a_scaling.py", "scripts/verify_track_a_semantics.py",
    "scripts/validate_track_a_learning.py", "scripts/local_gpu_worker.py", "scripts/local_training_runner.py",
    "scripts/local_endpoint_intents.py", "scripts/local_native_worker.py", "scripts/local_trace_video.py",
    "scripts/local_policy_parity.py", "scripts/contact_task_worker.py", "scripts/contact_task_native.py",
    "scripts/local_layout_worker.py", "scripts/local_curriculum_states.py", "scripts/local_capture_diagnostics.py",
    "scripts/local_foot_probe.py", "configs/track_a_diverse_layouts_v1.json",
    "scripts/contact_task_policy.py", "scripts/contact_task_target_policy.py", "scripts/stage2_native.py",
    "pyproject.toml", "requirements.txt", "requirements-gpu.in", "requirements-gpu.lock",
    "requirements-ppo.in", "requirements-ppo.lock", LAYOUT, "configs/macro2_stage2_multilayout_contract_v1.json",
    f"{DEPLOY}/README.md", f"{DEPLOY}/setup.sh", f"{DEPLOY}/launch.sh", f"{DEPLOY}/preflight.py",
    *(f"{DEPLOY}/requirements-{kind}.in" for kind in ("common", "cuda12", "cuda13")),
    *(f"{DEPLOY}/requirements-{kind}.lock" for kind in ("cuda12", "cuda13")),
})
RECEIPTS = frozenset(f"{DEPLOY}/receipts/{kind}.json" for kind in ("evaluation", "source", "contract", "seed"))
ASSET_PINS = {p: digest for p, digest in BANKS.values()} | {
    f"{p}/{name}": digest for p, manifest, state in CHECKPOINTS.values()
    for name, digest in (("manifest.json", manifest), ("state.npz", state))
}


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _json(data):
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _unique_keys(pairs):
    document = dict(pairs)
    if len(document) != len(pairs):
        raise ValueError("Duplicate key in package JSON")
    return document


def _relative(name):
    if (not isinstance(name, str) or not SAFE_PATH.fullmatch(name)
            or any(p.startswith(".") or FORBIDDEN_NAME.search(p) for p in PurePosixPath(name).parts)):
        raise ValueError(f"Unsafe package path: {name!r}")
    return PurePosixPath(name)


def _read(root, name):
    """Do not follow a symlink even at an intermediate path component."""
    path = _relative(name)
    flags = os.O_DIRECTORY | os.O_NOFOLLOW
    directory = os.open(root, flags)
    try:
        for part in path.parts[:-1]:
            child = os.open(part, flags, dir_fd=directory)
            os.close(directory)
            directory = child
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        with os.fdopen(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise ValueError(f"Not a regular package input: {name}")
            return stream.read()
    finally:
        os.close(directory)


def _safe_bytes(name, raw):
    if name.endswith((".json", ".py", ".sh", ".in", ".lock", ".txt", ".toml", ".md")) and SECRET_BYTES.search(raw):
        raise ValueError(f"Possible credential in package input: {name}")


def _source_name(name):
    return name in STATIC_SOURCE or CONFIG_NAME.fullmatch(name) or MODULE_NAME.fullmatch(name)


def _check_config(value):
    """Packaged input paths must work from an arbitrary extraction directory."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key in ("bank", "checkpoint", "trace", "model_xml") and isinstance(item, str):
                _relative(item)
            _check_config(item)
    elif isinstance(value, list):
        for item in value:
            _check_config(item)


def _archive_receipts(root, payload):
    """Read archived JSON as data; do not import archived code or open traces."""
    def read(name):
        raw = _read(root, name)
        return json.loads(raw), _sha(raw)

    def source(directory):
        run, digest = read(f"{directory}/run.json")
        identity = run["source"]
        if not REVISION.fullmatch(identity["commit"]) or type(identity["dirty"]) is not bool:
            raise ValueError(f"Invalid historical source identity: {directory}")
        names = sorted(set(identity["sha256"]) & (set(payload) - set(ASSET_PINS)))
        hashes = {name: identity["sha256"][name] for name in names}
        if not hashes or any(not DIGEST.fullmatch(value) for value in hashes.values()):
            raise ValueError(f"Invalid historical source hashes: {directory}")
        return run["config"], dict(commit=identity["commit"], dirty=identity["dirty"],
            run_json_sha256=digest, sha256=hashes)

    sources, evaluations, seeds, contracts = {}, {}, {}, {}
    for key, (path, manifest_pin, state_pin) in CHECKPOINTS.items():
        manifest = json.loads(payload[f"{path}/manifest.json"])
        if (manifest["state_sha256"] != state_pin or manifest["versions"] != {"jax": "0.8.2", "optax": "0.2.8"}
                or manifest["curriculum"]["teacher_free"] is not True):
            raise ValueError(f"Checkpoint identity does not bind its state: {key}")
        contracts[key] = dict(path=path, manifest_sha256=manifest_pin, state_sha256=state_pin,
                              versions=manifest["versions"], contracts=manifest["contracts"], config=manifest["config"])

    for key, (run_id, checkpoint, bank, labels) in EVALUATIONS.items():
        directory = f"{LOCAL}/{run_id}"
        config, sources[run_id] = source(directory)
        result, digest = read(f"{directory}/result.json")
        env, env_digest = read(f"{directory}/environment.json")
        pin = CHECKPOINTS[checkpoint][2]
        selection = key == "staged20_selection"
        identity_matches = (result["final_checkpoint"].endswith(CHECKPOINTS[checkpoint][0]) if selection else
                            result["initial_checkpoint"]["state_sha256"] == pin)
        if result["complete"] is not True or not identity_matches or env["bank_sha256"] != BANKS[bank][1]:
            raise ValueError(f"Historical evaluation identity mismatch: {run_id}")
        profiles = {row["label"]: row for row in config["evaluation_profiles" if selection else "profiles"]}
        conditions = []
        for label in labels:
            profile, profile_digest = read(f"{directory}/{label}.json")
            rows = profile["rows"]
            if (profile["complete"] is not True or profile["optimizer_updates"] != 0
                    or profile["stats_adaptation"] is not False or profile["checkpoint"]["state_sha256"] != pin
                    or profile["profile"] != profiles[label] or len(rows) != config["nworld"]
                    or type(profiles[label].get("seed", 0)) is not int
                    or any(type(row[field]) is not bool for row in rows for field in ("success", "physical_valid"))):
                raise ValueError(f"Historical evaluation profile mismatch: {run_id}/{label}")
            conditions.append(dict(label=label, sha256=profile_digest, nworld=len(rows),
                successes=sum(row["success"] for row in rows), physical_valid=sum(row["physical_valid"] for row in rows),
                prepared_state_sha256=profile["initial_state_sha256"]))
        seeds[key] = dict(environment_seed=config["seed"], profiles=[profiles[label] for label in labels])
        evaluations[key] = dict(run_id=run_id, result_sha256=digest, environment_sha256=env_digest,
            checkpoint=checkpoint, bank=bank, horizon_s=env["contracts"]["environment"]["horizon_s"],
            starts=[start["id"] for start in json.loads(payload[BANKS[bank][0]])["starts"]], conditions=conditions)
        if selection:
            evaluations[key]["cumulative_learner_counters"] = result["cumulative_learner_counters"]

    directory = PurePosixPath(BANKS["heldout"][0]).parent
    config, sources[directory.name] = source(directory)
    result, digest = read(f"{directory}/result.json")
    if (result["complete"] is not True or result["selected_checkpoint"]["state_sha256"] != CHECKPOINTS["staged20"][2]
            or result["training_allowed"] is not False):
        raise ValueError("Historical heldout authoring identity mismatch")
    evaluations["heldout_authoring"] = dict(run_id=directory.name, result_sha256=digest, checkpoint="staged20",
                                           bank="heldout", training_allowed=False)
    seeds["heldout_authoring"] = dict(environment_seed=config["seed"])

    documents = {
        "source": dict(runs=sources, scope="Saved run metadata; source archives were not read or executed"),
        "contract": dict(checkpoints=contracts, banks={k: dict(path=p, sha256=d) for k, (p, d) in BANKS.items()},
                         layout_registry_sha256=_sha(payload[LAYOUT])),
        "evaluation": dict(runs=evaluations, scope="Historical saved outcomes, not a remote requalification"),
        "seed": dict(runs=seeds, scope="Environment/reset seeds and per-profile action seeds are distinct"),
    }
    return {f"{DEPLOY}/receipts/{kind}.json": _json(dict(schema=f"track_a_{kind}_receipt_v1", **document))
            for kind, document in documents.items()}


def _check_inventory(manifest):
    files = manifest["files"]
    source = manifest["source"]
    if (manifest["schema"] != SCHEMA or not REVISION.fullmatch(source["commit"])
            or type(source["dirty"]) is not bool or source["note"] != SOURCE_NOTE
            or not (STATIC_SOURCE | set(ASSET_PINS) | RECEIPTS) <= files.keys()
            or not any(CONFIG_NAME.fullmatch(name) for name in files)
            or "src/boulder_v1/__init__.py" not in files):
        raise ValueError("Invalid or incomplete Track A manifest")
    for name, digest in files.items():
        _relative(name)
        if (not DIGEST.fullmatch(digest) or not (_source_name(name) or name in ASSET_PINS or name in RECEIPTS)
                or name in ASSET_PINS and ASSET_PINS[name] != digest):
            raise ValueError(f"Invalid manifest entry: {name}")
    if source["sha256"] != {name: digest for name, digest in files.items() if _source_name(name)}:
        raise ValueError("Manifest source inventory mismatch")


def verify_package(root):
    """Check an extracted, immutable package tree and return its manifest."""
    root = Path(root).absolute()
    manifest = json.loads(_read(root, MANIFEST), object_pairs_hook=_unique_keys)
    _check_inventory(manifest)
    expected = set(manifest["files"]) | {MANIFEST}
    directories = {p.as_posix() for name in expected for p in PurePosixPath(name).parents if p.parts}
    for path in root.rglob("*"):
        name = path.relative_to(root).as_posix()
        mode = path.lstat().st_mode
        if not (stat.S_ISREG(mode) and name in expected or stat.S_ISDIR(mode) and name in directories):
            raise ValueError(f"Unexpected package path or file type: {name}")
    for name, digest in manifest["files"].items():
        if _sha(_read(root, name)) != digest:
            raise ValueError(f"Package hash mismatch: {name}")
    return manifest


def _git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def build_package(repo, archive):
    """Create a new tar.gz, never overwriting any existing file."""
    root = Path(repo).absolute()
    if Path(_git(root, "rev-parse", "--show-toplevel")) != root:
        raise ValueError("Build from the top level of the Track A git worktree")
    commit = _git(root, "rev-parse", "HEAD")
    dirty = bool(_git(root, "status", "--porcelain", "--untracked-files=normal"))
    modules = {p for p in _git(root, "ls-files", "src/boulder_v1").splitlines() if MODULE_NAME.fullmatch(p)}
    configs = {p.relative_to(root).as_posix() for p in (root/"configs").glob("track_a_cloud*.json")
               if CONFIG_NAME.fullmatch(p.relative_to(root).as_posix())}
    if not configs or not (root / DRIVER).is_file():
        raise ValueError("Main's cloud driver and configs/track_a_cloud*.json must be ready before building")
    payload = {}
    for name in sorted(STATIC_SOURCE | modules | configs | ASSET_PINS.keys()):
        raw = _read(root, name)
        if name in ASSET_PINS and _sha(raw) != ASSET_PINS[name]:
            raise ValueError(f"Frozen asset pin mismatch: {name}")
        _safe_bytes(name, raw)
        payload[name] = raw
    foundation = json.loads(payload[LAYOUT])["foundation"]
    if (foundation["source_bank"], foundation["source_bank_sha256"]) != BANKS["foundation"]:
        raise ValueError("Factory foundation binding changed")
    for name in configs:
        config = json.loads(payload[name], object_pairs_hook=_unique_keys)
        if not isinstance(config, dict):
            raise ValueError(f"Cloud config is not a JSON object: {name}")
        _check_config(config)
    payload.update(_archive_receipts(root, payload))
    files = {name: _sha(raw) for name, raw in sorted(payload.items())}
    manifest = dict(schema=SCHEMA, source=dict(commit=commit, dirty=dirty, note=SOURCE_NOTE,
        sha256={name: digest for name, digest in files.items() if _source_name(name)}), files=files)
    _check_inventory(manifest)
    payload[MANIFEST] = _json(manifest)
    archive = Path(archive)
    with archive.open("xb") as stream:
        try:
            with gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as compressed:
                with tarfile.open(fileobj=compressed, mode="w", format=tarfile.USTAR_FORMAT) as bundle:
                    for name, raw in sorted(payload.items()):
                        info = tarfile.TarInfo(name)
                        info.size, info.mode = len(raw), 0o644
                        bundle.addfile(info, io.BytesIO(raw))
        except BaseException:
            archive.unlink()
            raise
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build")
    build.add_argument("archive", type=Path)
    build.add_argument("--repo", type=Path, default=ROOT)
    verify = commands.add_parser("verify")
    verify.add_argument("root", type=Path, nargs="?", default=ROOT)
    args = parser.parse_args()
    try:
        if args.command == "build":
            manifest = build_package(args.repo, args.archive)
            with args.archive.open("rb") as stream:
                print(f"{hashlib.file_digest(stream, 'sha256').hexdigest()}  {args.archive}")
        else:
            manifest = verify_package(args.root)
        print(f"{args.command}: {len(manifest['files'])} files; source {manifest['source']['commit']}")
    except (OSError, ValueError, TypeError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{args.command}: {error}\n")


if __name__ == "__main__":
    main()
