"""Backend-free E1 contracts shared by the queue, sealer and evidence producers.

Source identity covers worktree bytes (including untracked additions) throughout
src/, scripts/ and configs/, plus the root dependency/build manifests. It is
deliberately conservative: even unrelated source edits invalidate fresh evidence.
Generated __pycache__ directories are not sources. Runtime pins cover Python and
key installed distribution versions, not native driver or wheel byte attestation.
"""

from hashlib import sha256
from importlib import metadata
import json
import math
from pathlib import Path
import re
import sys

from scripts import run_c_transfer_queue as q


TARGETS = {"replicate": 32_768, "improved-release": 98_304, "connected-pilot": 32_768, "mixed-connected": 524_288}
FAMILIES = {"improved-release": "improved_release", "connected-pilot": "connected"}
BANKS = ("train", "development")
CONNECTED_PRESET, CONNECTED_LAYOUT = "unified_c_core_connected_v1", "c_connected_high_step"
CORE_TASK = "core_connected"
ACTION = dict(id="c_contact_aware_transfer_action_v1", size=40, active=40)
OBSERVATION = dict(id="c_contact_aware_transfer_obs_v2", size=196)
PHYSICAL_ACCEPTANCE = "c_tread_acceptance_v2"
# gpu_learning.frozen_identity_contract(196), pinned without importing the learner/backend.
NORMALIZATION = dict(id="frozen_identity_v1", source="fixed_no_data",
                     stats_sha256="7e3591c2c8335db46e8e127b37194e42619286ec799ab3b0c94c67259381294f")
MEASUREMENT_SCHEMA = "c_connected_physical_v2"
PACKAGES = ("mujoco", "mujoco-mjx", "mujoco-warp", "warp-lang", "jax", "jaxlib", "optax", "numpy", "scipy", "ml-dtypes")
CUDA_PACKAGES = tuple(f"jax-cuda{v}-{kind}" for v in (12, 13) for kind in ("plugin", "pjrt"))
METRICS = ("full_reference_n", "initial_source_n", "source_normal_n", "source_gap_m", "source_manifolds",
           "separated_dwell_s", "source_separated", "destination_normal_n", "destination_dwell_s", "phase_resets",
           "destination_loaded_latch", "evaluated_phase", "peak_touch_closing_mps")


def check_route(route):
    q.require(route != "mixed-connected", "524288-decision mixed-connected route is blocked")
    q.require(route in TARGETS, f"Unknown C connected route: {route}")


def number(value):
    q.require(type(value) in (float, int) and math.isfinite(value), f"Not a finite physical measurement: {value!r}")
    return value


def strict_json(data):
    def pairs(items):
        out = dict(items)
        q.require(len(out) == len(items), "Duplicate JSON field")
        return out

    def nonfinite(value):
        raise q.QueueError(f"Non-finite JSON constant: {value}")

    return json.loads(data, object_pairs_hook=pairs, parse_constant=nonfinite, parse_float=lambda x: number(float(x)))


def same_json(left, right):
    # Python equality conflates booleans, integers and floats.
    def canonical(value):
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)

    return canonical(left) == canonical(right)


def pinned_json(path, root, expected=None):
    q.require(path.is_relative_to(root) and path == path.resolve() and path.is_file(),
              f"Missing or unsafe evidence file: {path}")
    data = path.read_bytes()
    actual = sha256(data).hexdigest()
    q.require(expected is None or actual == expected, f"Evidence digest mismatch: {path}")
    return strict_json(data), actual


def linked_json(root, pin):
    q.require(isinstance(pin, dict) and set(pin) == {"path", "sha256"}
              and isinstance(pin["sha256"], str) and re.fullmatch(r"[0-9a-f]{64}", pin["sha256"]),
              "Invalid evidence link")
    name = Path(pin["path"])
    q.require(not name.is_absolute() and name.as_posix() == pin["path"] and ".." not in name.parts,
              "Evidence links must be canonical relative paths inside the readiness directory")
    return pinned_json(root / name, root, pin["sha256"])[0]


def project_sources(repo):
    def files(directory):
        q.require(directory.is_dir() and not directory.is_symlink(), f"Unsafe source directory: {directory}")
        for path in sorted(directory.iterdir()):
            q.require(not path.is_symlink(), f"Unsafe source link: {path}")
            if path.is_dir():
                if path.name != "__pycache__":
                    yield from files(path)
            else:
                yield path

    paths = [p for name in ("src", "scripts", "configs") for p in files(repo / name)]
    paths.extend(p for p in repo.iterdir() if p.name == "pyproject.toml" or p.name.startswith("requirements"))
    out = {}
    for path in sorted(paths):
        q.require(path == path.resolve() and path.is_file(), f"Missing or unsafe project source: {path}")
        out[path.relative_to(repo).as_posix()] = q.sha(path)
    return out


def runtime_identity(python, versions):
    packages = {}
    for name, version in versions:
        name = re.sub(r"[-_.]+", "-", name.lower())
        if name in PACKAGES or name in CUDA_PACKAGES or name.startswith("nvidia-"):
            q.require(name not in packages and isinstance(version, str) and bool(version),
                      f"Ambiguous or invalid runtime package: {name}")
            packages[name] = version
    q.require(set(PACKAGES) <= packages.keys(), "Required runtime packages are absent")
    return dict(python=python, packages=packages)


def runtime_versions():
    return runtime_identity(sys.version, ((d.metadata["Name"], d.version) for d in metadata.distributions()))


def carrier_for(route, model):
    check_route(route)
    q.require(route in FAMILIES, "Only conditional routes use the core carrier")
    q.require(isinstance(model, str) and re.fullmatch(r"[0-9a-f]{64}", model), "Invalid model digest")
    return dict(preset=CONNECTED_PRESET, layout=CONNECTED_LAYOUT, task=CORE_TASK, family=FAMILIES[route],
                distribution="fixed", model_sha256=model, action=dict(ACTION), observation=dict(OBSERVATION),
                physical_acceptance=PHYSICAL_ACCEPTANCE, normalization=dict(NORMALIZATION))


def check_physical(metrics, route, *, positive, elapsed):
    """Validate actual episode columns, not success flags or per-case averages."""
    q.require(isinstance(metrics, dict) and set(METRICS) <= metrics.keys(),
              "Missing corrected core physical measurements")
    m = {key: number(metrics[key]) for key in METRICS}
    reference, initial = m["full_reference_n"], m["initial_source_n"]
    q.require(reference > 0 and initial >= .8 * reference,
              "Readiness must start from a measured loaded source")
    # Fixed carrier: 83 decisions of 100 ms, with a 2 ms physics clock.
    q.require(0 < number(elapsed) <= 8.3005 and (positive or elapsed >= 8.2995),
              "Invalid witness duration or incomplete hold horizon")
    q.require(m["phase_resets"] == 0 and m["source_separated"] == int(positive),
              "Readiness needs a continuous episode with the correct separation state")
    load, gap, manifolds = (m[key] for key in ("source_normal_n", "source_gap_m", "source_manifolds"))
    separated, dest, dwell = (m[key] for key in ("separated_dwell_s", "destination_normal_n", "destination_dwell_s"))
    if positive:
        q.require(.2 <= separated <= elapsed and gap > .0002 and load == manifolds == 0,
                  "Positive witness lacks physical source departure")
    else:
        q.require(load >= .2 * reference and manifolds >= 1 and manifolds == int(manifolds) and separated == 0,
                  "Hold lost source support or registered separation")
    landing = positive and route == "connected-pilot"
    if landing:
        q.require(dest >= 82.404 and 1. <= dwell and separated + dwell <= elapsed,
                  "Connected witness lacks a loaded destination dwell after departure")
    else:
        q.require(dest == dwell == 0, "Release-only or hold witness contacted the destination")
    q.require(m["evaluated_phase"] == (4 if landing else 1 if positive else 0)
              and m["destination_loaded_latch"] == int(landing)
              and 0 <= m["peak_touch_closing_mps"] <= (.010 if landing else 0),
              "Core witness has the wrong terminal phase, destination latch or touch speed")
    return m


def comparable_start(first, second):
    q.require(abs(first["full_reference_n"] - second["full_reference_n"]) <= .05
              and abs(first["initial_source_n"] - second["initial_source_n"]) <= 2,
              "Witnesses did not start from comparable source loads")
