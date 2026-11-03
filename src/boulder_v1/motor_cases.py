"""Protocol-pinned, profile-independent motor case construction, never execution.

``case_fixture`` returns (model, fresh data, scene, profile, seed, metadata), like
make_natural_fixture. The seed is reference geometry, NOT an initialized episode
or physical success. Source failures raise ValueError with ``metadata`` attached;
there is no retry, relocated hold, reset, native step, or readiness claim here.

Pure ``scaled_profile`` and ``transform_world`` permit checks without source IK.
Their numerical domain is deliberately bounded: profile factors [0.5, 1.5],
target offsets +/-0.1 m/component, friction [1e-6, 10], hand quality [1e-6, 1].
Only the seven physical profile fields declared by this protocol are supported;
names, reserved power metadata and ROM/safety-limit changes are not variations.
This module does not allocate evaluation cells or authorize any native starts.
"""
from collections.abc import Mapping
from dataclasses import replace
import hashlib
import json
import math
from numbers import Real
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .contact_ik import solve_contact_pose
from .geometry_preflight import contact_pairs, inspect_pose_geometry
from .mjcf_builder import build_mjcf
from .natural_climbing import make_natural_fixture
from .schema import Affordance, BoulderScene, ClimberProfile, Limb, SourceType


PROTOCOL_PATH = Path(__file__).resolve().parents[2] / "configs/macro2_experiment_protocol.json"
PROTOCOL_SHA256 = "9fdd47fe89c59da43a58c4c816ab4a051e2a1b03eb8c88db72984de863781029"
PROFILE_BANK = "profile_scales_relative_to_ClimberProfile_defaults"
WORLD_BANK = "worlds_fixed_independently_of_profile"
PROFILE_FIELDS = frozenset(("upper_arm_length", "forearm_length", "thigh_length",
    "shin_length", "mass_scale", "strength_scale", "grip_capacity"))
WORLD_FIELDS = frozenset(("hand_target_delta_xyz_m", "foot_target_delta_xyz_m",
    "foot_friction", "hand_quality"))
HAND_TARGETS = frozenset(("reach_target", "left_reach_target"))
FOOT_TARGETS = frozenset(("foot_target", "right_foot_target"))
SOURCE_COMPRESSION_M = 1e-6


def _bounded(value, name, low, high):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real in [{low}, {high}]")
    try:
        value = float(value)
    except (ValueError, OverflowError):
        raise ValueError(f"{name} must be a finite real in [{low}, {high}]") from None
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} must be a finite real in [{low}, {high}]")
    return value


def scaled_profile(profile_key, scales):
    """Pure scaling relative to ClimberProfile defaults, not to a previous case.

    The name is an audit label only. An empty scale map is the unchanged physical
    profile; renaming it cannot create a physical holdout. The bank's baseline
    retains the original ``baseline`` name to preserve nominal XML bytes.
    """
    if not isinstance(profile_key, str) or not profile_key.strip():
        raise ValueError("Require a nonempty profile key")
    if not isinstance(scales, Mapping) or not set(scales) <= PROFILE_FIELDS:
        raise ValueError("Profile scales must name only declared physical fields")
    base = ClimberProfile("baseline")
    changes = {name: getattr(base, name) * _bounded(value, name, .5, 1.5)
        for name, value in scales.items()}
    return replace(base, name="baseline" if profile_key == "train_baseline" else profile_key, **changes)


def _world_values(world):
    if not isinstance(world, Mapping) or set(world) != WORLD_FIELDS:
        raise ValueError("World must contain exactly the four declared physical fields; no source offsets")
    checked = {}
    for name in ("hand_target_delta_xyz_m", "foot_target_delta_xyz_m"):
        vector = world[name]
        if not isinstance(vector, (tuple, list)) or len(vector) != 3:
            raise ValueError(f"{name} must be an ordered three-component vector")
        checked[name] = tuple(_bounded(v, name, -.1, .1) for v in vector)
    checked["foot_friction"] = _bounded(world["foot_friction"], "foot_friction", 1e-6, 10.)
    checked["hand_quality"] = _bounded(world["hand_quality"], "hand_quality", 1e-6, 1.)
    return checked


def transform_world(scene, world):
    """Pure transform of the ORIGINAL nominal scene, with no profile input.

    Only the four target positions move. Every GRASP region (sources included)
    gets the declared absolute grip_quality; every STEP/SMEAR region gets the
    declared absolute friction. IDs, normals, shapes, dimensions, walls and source
    positions are preserved. Apply once to the nominal scene, not cumulatively.
    """
    world = _world_values(world)
    if not isinstance(scene, BoulderScene) or set(scene.start_configuration) != set(Limb):
        raise ValueError("Require the fixed natural scene with all four source contacts")
    targets = HAND_TARGETS | FOOT_TARGETS
    if (not targets <= {r.id for r in scene.contact_regions}
            or targets & set(scene.start_configuration.values())):
        raise ValueError("Require four distinct targets, never aliased to source holds")
    for name in targets | set(scene.start_configuration.values()):
        region = scene.region(name)
        is_hand = name in HAND_TARGETS or any(
            limb.is_hand and hold == name for limb, hold in scene.start_configuration.items())
        if region.source_type != SourceType.HOLD or (
                Affordance.GRASP if is_hand else Affordance.STEP) not in region.affordances:
            raise ValueError("Require eligible fixed HOLD sources and targets")
    regions = []
    for region in scene.contact_regions:
        changes = {}
        if region.id in targets:
            delta = world["hand_target_delta_xyz_m" if region.id in HAND_TARGETS else "foot_target_delta_xyz_m"]
            changes["position"] = tuple(p + d for p, d in zip(region.position, delta))
        if Affordance.GRASP in region.affordances:
            changes["grip_quality"] = world["hand_quality"]
        if region.affordances & {Affordance.STEP, Affordance.SMEAR}:
            changes["friction"] = world["foot_friction"]
        regions.append(replace(region, **changes) if changes else region)
    return replace(scene, contact_regions=tuple(regions))


def _protocol():
    content = PROTOCOL_PATH.read_bytes()
    if hashlib.sha256(content).hexdigest() != PROTOCOL_SHA256:
        raise ValueError("Motor case protocol SHA256 differs from the pinned design")
    return json.loads(content)


def _row(protocol, bank, key):
    if not isinstance(key, str) or key not in protocol[bank]:
        raise ValueError(f"Unknown protocol case key in {bank}: {key!r}")
    return protocol[bank][key]


def case_profile(profile_key="train_baseline"):
    """Return a fresh physical profile for a name in the pinned protocol bank."""
    return scaled_profile(profile_key, _row(_protocol(), PROFILE_BANK, profile_key))


def case_fixture(profile_key="train_baseline", world_key="train_nominal", dt=.002):
    """Construct one case without initializing or advancing native state.

    Always obtain the nominal world and seed from the baseline fixture, NEVER a
    changed-profile fixture. Changes are applied before compilation and one local
    source solve. Baseline seed compression is removed before that solve, then
    the same declared 1 um compression is applied once to its result. Returned
    data remains fresh; only the returned seed carries the reference pose.
    """
    dt = _bounded(dt, "dt", .001, .002)
    if dt not in (.001, .002):
        raise ValueError("Require a 1 or 2 ms native clock")
    protocol = _protocol()
    scales = _row(protocol, PROFILE_BANK, profile_key)
    profile = scaled_profile(profile_key, scales)
    world = _world_values(_row(protocol, WORLD_BANK, world_key))
    model, data, nominal_scene, baseline, baseline_seed, original = make_natural_fixture(
        ClimberProfile("baseline"), dt)
    scene = transform_world(nominal_scene, world)
    unchanged = profile == baseline and scene == nominal_scene
    xml = original["mjcf_xml"]
    seed = baseline_seed
    if unchanged:
        scene, profile = nominal_scene, baseline
    else:
        tree = ET.fromstring(build_mjcf(scene, profile))
        tree.find("option").attrib.update(timestep=str(dt), iterations="100", tolerance="1e-10")
        xml = ET.tostring(tree, encoding="unicode")
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
    metadata = dict(original, case=dict(profile_key=profile_key, world_key=world_key),
        protocol_id=protocol["protocol_id"], protocol_sha256=PROTOCOL_SHA256,
        profile_key=profile_key, world_key=world_key, profile_scales=dict(scales), world=world,
        profile=profile.to_dict(), scene=scene.to_dict(), timestep_s=dt,
        mjcf_xml=xml, model_xml_sha256=hashlib.sha256(xml.encode()).hexdigest(),
        seed_qpos=None, source_compression_m=SOURCE_COMPRESSION_M,
        source_seed_origin="nominal_baseline_profile_independent",
        source_geometry_classification="SOURCE_IK_UNRESOLVED", physical_success=False,
        native_steps=0, scope="Source construction and scratch geometry only; no physical qualification")
    try:
        if not unchanged:
            initial = np.asarray(baseline_seed).copy()
            initial[2] += SOURCE_COMPRESSION_M
            solved = solve_contact_pose(model, scene, profile, initial, scene.start_configuration)
            metadata["source_ik"] = dict(admitted=solved.admitted, converged=solved.converged,
                iterations=solved.iterations, reason=solved.reason, scope="Scratch admission only")
            if not solved.admitted:
                raise ValueError(f"Motor case {profile_key}/{world_key} source unresolved: {solved.reason}")
            seed = np.asarray(solved.qpos).copy()
            seed[2] -= SOURCE_COMPRESSION_M
        metadata["source_geometry_classification"] = "SOURCE_GEOMETRY_UNRESOLVED"
        geometry = inspect_pose_geometry(model, seed, contact_pairs(model, scene.start_configuration))
        metadata.update(seed_qpos=tuple(float(v) for v in seed), source_geometry=geometry.to_dict(),
            source_geometry_classification=geometry.classification)
        if not geometry.feasible:
            raise ValueError(f"Motor case {profile_key}/{world_key} source geometry unresolved: {geometry.reason}")
    except ValueError as error:
        metadata["source_failure_reason"] = str(error)
        error.metadata = metadata
        raise
    return model, data, scene, profile, seed, metadata
