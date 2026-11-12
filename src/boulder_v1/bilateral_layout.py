"""Versioned bilateral world geometry; no inherited Stage2 qualification.

Pure candidates are reproducible geometry proposals. Only a proven new-account
worker may call author_bank, which performs metered static solves/admission, not
integration, imitation, or force application. The legacy V1 contract stays intact.
"""
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import random
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from . import weight_shift_layout as legacy
from .contact_geometry import Frame, canonical_geometry
from .mjcf_builder import build_mjcf
from .natural_stance import admit_pose
from .schema import ClimberProfile, Limb
from .weight_shift_curriculum import geometry_id, GEOMETRIC_CHECKS
from .whole_body_motion import reference_frames
from .whole_body_reference import solve_whole_body_reference

__all__ = ["contract", "layout_candidate", "assert_layout_split", "make_fixture", "author_bank"]

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / "configs/macro2_bilateral_layouts_v1.json"
AUTH = ROOT / "configs/macro2_stage2_long_authorization_v1.json"
SOURCE_BANK = ROOT / "outputs/macro2-natural-rest-v1/fdbe6b3ed7284014ad9371d9250c0781/bank.json"
FIXTURE = legacy.FIXTURE
HOLD_ORDER = legacy.HOLD_ORDER
_scene = legacy._scene


def contract():
    return json.loads(CONTRACT.read_text())


def _digest(document):
    return hashlib.sha256(json.dumps(document, sort_keys=True, separators=(",", ":"),
        allow_nan=False).encode()).hexdigest()


def _layout_scene(base_scene, parameters):
    scene = deepcopy(base_scene)
    # Do not re-normalize or round the original center floats, even for XML.
    if parameters == [1, 1, 0, 0, 0, 0, 0, 0, 1, 1]:
        return scene
    base = _scene(base_scene)
    supports = {limb: base.region(base.start_configuration[limb]) for limb in Limb}
    mids = {hand: sum(r.position[0] for l, r in supports.items() if l.is_hand == hand)/2
            for hand in (True, False)}
    pitch, roll, yaw = map(math.radians, parameters[5:8])
    cp, sp, cr, sr, cy, sy = (math.cos(pitch), math.sin(pitch), math.cos(roll),
        math.sin(roll), math.cos(yaw), math.sin(yaw))
    foot_rotation = np.array(((cr, 0., sr), (0., 1., 0.), (-sr, 0., cr))) @ np.array(
        ((1., 0., 0.), (0., cp, -sp), (0., sp, cp)))
    hand_rotation = np.array(((cy, -sy, 0.), (sy, cy, 0.), (0., 0., 1.)))
    rows = {row["id"]: row for row in scene["contact_regions"]}
    for limb, region in supports.items():
        row = rows[region.id]
        sign = 1. if limb.value.startswith("LEFT") else -1.
        position = list(region.position)
        scale = parameters[0 if limb.is_hand else 1]
        position[0] = mids[limb.is_hand] + scale*(position[0] - mids[limb.is_hand])
        rotation = hand_rotation if limb.is_hand else foot_rotation
        changed = replace(region, normal=tuple(rotation @ region.normal))
        row["normal"] = list(changed.normal)
        if limb.is_hand:
            position[2] += parameters[2] + sign*parameters[4]/2
        else:
            hx, hy, hz = region.half_size
            changed = replace(changed, half_size=(hx*parameters[9], hy*parameters[8], hz))
            old_r = np.asarray(canonical_geometry(region).body_frame.rotation)
            new_r = np.asarray(canonical_geometry(changed).body_frame.rotation)
            top = region.position[2] + hz*old_r[2, 2] + sign*parameters[3]/2
            position[2] = float(top - hz*new_r[2, 2])
            position[1] = -float(np.abs(new_r[1]) @ changed.half_size)
            row["half_size"] = list(changed.half_size)
        row["position"] = position
    return scene


def layout_candidate(base_scene, region_id, seed=None):
    """Generate an exact bounded proposal, never a physically qualified child."""
    rules = contract()
    if geometry_id(base_scene) != rules["foundation"]["geometry_id"]:
        raise ValueError("Require the exact pinned foundation geometry")
    region = next((r for r in rules["candidate_regions"] if r["id"] == region_id), None)
    if region is None:
        raise ValueError("Unknown declared bilateral layout region")
    if seed is not None and type(seed) is not int:
        raise ValueError("Explicit non-boolean integer layout seed required")
    values = list(region["center"])
    if seed is not None:
        rng = random.Random(seed)
        values = [c + rng.uniform(-h, h) for c, h in zip(values, rules["randomization_half_width"])]
    scene = _layout_scene(base_scene, values)
    return dict(schema=rules["candidate_schema"], family=rules["family"], region_id=region_id,
        partition=region["partition"], parameters=values, randomization_seed=seed,
        source_base_scene=deepcopy(base_scene), source_base_scene_sha256=_digest(base_scene),
        scene=scene, geometry_id=geometry_id(scene),
        parent_geometry_id=geometry_id(_layout_scene(base_scene, region["center"])),
        geometry_only=True, physical_qualified=False, model_sha256=None, profile_sha256=None,
        geometric_checks={k: False for k in GEOMETRIC_CHECKS},
        stage2_task_qualifications={k: False for k in rules["qualification"]["tasks"]},
        scope="World geometry only; no integrated hold, unloading, redistribution or generalization evidence")


def _mirror_id(scene):
    mirror = deepcopy(scene)
    for row in mirror["contact_regions"]:
        for key in ("position", "normal"):
            row[key] = [-row[key][0], *row[key][1:]]
    for row in mirror["walls"]:
        for key in ("center", "normal"):
            row[key] = [-row[key][0], *row[key][1:]]
    for kind in ("HAND", "FOOT"):
        left, right = "LEFT_" + kind, "RIGHT_" + kind
        contacts = mirror["start_configuration"]
        contacts[left], contacts[right] = contacts[right], contacts[left]
    return geometry_id(mirror)


def assert_layout_split(candidates):
    """Check identity, disjoint regions, and exact seed/parent/scene regeneration."""
    rules = contract()
    regions = {r["id"]: r for r in rules["candidate_regions"]}
    widths = rules["randomization_half_width"]
    for a in regions.values():
        for b in regions.values():
            if a["partition"] == b["partition"]:
                continue
            for mirrored in (False, True):
                center = [(-v if mirrored and i in (3, 4, 6, 7) else v)
                          for i, v in enumerate(b["center"])]
                if all(abs(x-y) <= 2*h for x, y, h in zip(a["center"], center, widths)):
                    raise ValueError("Training and held-out geometry regions overlap or mirror")
    owners = {}
    for item in candidates:
        try:
            region = regions.get(item["region_id"])
            if (item["schema"] != rules["candidate_schema"] or item["family"] != rules["family"]
                    or region is None or item["partition"] != region["partition"]):
                raise ValueError("Unknown or relabeled bilateral layout region/schema")
            values = item["parameters"]
            if (len(values) != len(widths) or any(type(v) not in (int, float) or not math.isfinite(v)
                    or abs(v-c) > h for v, c, h in zip(values, region["center"], widths))):
                raise ValueError("Geometry proposal lies outside its declared parameter region")
            base = item["source_base_scene"]
            if (geometry_id(base) != rules["foundation"]["geometry_id"]
                    or _digest(base) != item["source_base_scene_sha256"]):
                raise ValueError("Layout source-base foundation fingerprint mismatch")
            expected = layout_candidate(base, item["region_id"], item["randomization_seed"])
            if values != expected["parameters"]:
                raise ValueError("Layout parameters do not match their declared seed")
            if item["parent_geometry_id"] != expected["parent_geometry_id"]:
                raise ValueError("Layout parent geometry mismatch")
            if (_digest(item["scene"]) != _digest(expected["scene"])
                    or item["geometry_id"] != geometry_id(item["scene"])):
                raise ValueError("Exact scene does not match its declared parameter region")
            for identity in (item["geometry_id"], _mirror_id(item["scene"])):
                if identity in owners and owners[identity] != item["partition"]:
                    raise ValueError("Geometry or mirrored alias leaked across layout partitions")
                owners[identity] = item["partition"]
        except (KeyError, TypeError, OverflowError) as error:
            raise ValueError("Malformed bilateral layout candidate") from error


def _foundation():
    """Read bank bytes and new authorization only, never historical supervisors/SQL."""
    rules = contract()["foundation"]
    authority = json.loads(AUTH.read_text())
    pins = authority["old_account_sha256"]
    raw = SOURCE_BANK.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if (authority["authorization_id"] != "macro2-stage2-long-v1"
            or str(SOURCE_BANK.relative_to(ROOT)) != rules["source_bank"]
            or digest != rules["source_bank_sha256"] or digest != pins.get(str(SOURCE_BANK))):
        raise ValueError("Bilateral foundation source-bank pin mismatch")
    source = json.loads(raw)
    metadata = source["fixture_metadata"]
    xml_hash = hashlib.sha256(metadata["mjcf_xml"].encode()).hexdigest()
    if (source["schema"] != "stage1_pose_bank_v1" or source["fixture"] != FIXTURE
            or metadata["fixture"] != FIXTURE or geometry_id(metadata["scene"]) != rules["geometry_id"]
            or xml_hash != rules["model_xml_sha256"] or xml_hash != source["model_xml_sha256"]
            or xml_hash != metadata["model_xml_sha256"]
            or xml_hash != pins.get(str(SOURCE_BANK.with_name("model.xml")))
            or source["physical_parameters"] != metadata["profile"]
            or metadata["profile"] != ClimberProfile("baseline").to_dict()):
        raise ValueError("Bilateral foundation model/scene/profile binding mismatch")
    nominal = [s for s in source["starts"] if s["id"] == FIXTURE + "_nominal"]
    if len(nominal) != 1 or nominal[0]["qpos"] != metadata["seed_qpos"]:
        raise ValueError("Require the exact original cold nominal source")
    return source, digest


def _model_xml(scene, profile):
    tree = ET.fromstring(build_mjcf(scene, profile))
    tree.find("option").attrib.update(timestep="0.002", iterations="100", tolerance="1e-10")
    return ET.tostring(tree, encoding="unicode")


def _geometry_metadata(layout):
    scene = _scene(layout["scene"])
    return dict(base_fixture=FIXTURE,
        fixture_abi_scope="Legacy construction ABI, not a fixed tread-angle assertion",
        actual_normals={r.id: list(r.normal) for r in scene.contact_regions},
        tread_degrees={r.id: dict(inclination_deg=math.degrees(math.acos(float(np.clip(
            canonical_geometry(r).foot_frame.normal[2], -1., 1.)))),
            pitch_delta_deg=layout["parameters"][5], roll_deg=layout["parameters"][6])
            for r in scene.contact_regions if r.id.endswith("foot")})


def make_fixture(bank, profile=None):
    """Validate V2 scene/profile/exact XML, then construct fresh legacy ABI owners."""
    if isinstance(bank, (str, Path)):
        bank = json.loads(Path(bank).read_text())
    if not isinstance(bank, dict):
        raise ValueError("Require a bilateral pose-bank dictionary or Path")
    try:
        layout, metadata = bank["layout"], bank["fixture_metadata"]
        assert_layout_split([layout])
        physical = ClimberProfile(**metadata["profile"])
        if (physical.to_dict() != ClimberProfile("baseline").to_dict()
                or profile is not None and (not isinstance(profile, ClimberProfile) or profile != physical)):
            raise ValueError("Bilateral layouts require the exact baseline profile")
        source, _ = _foundation()
        original = source["fixture_metadata"]
        if _digest(layout["source_base_scene"]) != _digest(original["scene"]):
            raise ValueError("Bilateral source-base scene differs from the pinned foundation")
        scene = _scene(layout["scene"])
        xml = (original["mjcf_xml"] if layout["scene"] == original["scene"]
               else _model_xml(scene, physical))
        digest = hashlib.sha256(xml.encode()).hexdigest()
        if (metadata["scene"] != layout["scene"] or geometry_id(scene.to_dict()) != layout["geometry_id"]
                or metadata["mjcf_xml"] != xml or digest != bank["model_xml_sha256"]
                or digest != metadata["model_xml_sha256"] or digest != layout["model_sha256"]
                or _digest(physical.to_dict()) != layout["profile_sha256"]
                or bank["physical_parameters"] != physical.to_dict()
                or any(metadata.get(k) != v for k, v in _geometry_metadata(layout).items())):
            raise ValueError("Bilateral exact scene/model/profile/geometry metadata binding mismatch")
        detached = deepcopy(bank)
        del detached["layout"]  # The legacy split validator only understands V1.
        return legacy.make_fixture(detached, profile=profile)
    except (KeyError, TypeError, OverflowError) as error:
        raise ValueError("Malformed bilateral pose bank") from error


class _AuthoringStopped(RuntimeError):
    pass


def author_bank(c, budget):
    """Worker-only independent starts; no trajectory/action labels or integration."""
    if c.get("fixture", FIXTURE) != FIXTURE:
        raise ValueError("Bilateral layouts require the symmetric_slope15 foundation ABI")
    if type(c.get("candidate", 0)) is not int or c.get("candidate", 0) != 0:
        raise ValueError("Bilateral cold-frame authoring requires candidate 0")
    budget.check()
    source, source_hash = _foundation()
    original = source["fixture_metadata"]
    layout = layout_candidate(original["scene"], c.get("layout_id", "anchor15"), c.get("layout_seed"))
    assert_layout_split([layout])
    metadata = deepcopy(original)
    scene = _scene(layout["scene"])
    profile = ClimberProfile(**original["profile"])
    anchor = layout["scene"] == original["scene"]
    if not anchor:
        metadata["mjcf_xml"] = _model_xml(scene, profile)
    digest = hashlib.sha256(metadata["mjcf_xml"].encode()).hexdigest()
    metadata.pop("tread_slope_deg", None)
    metadata.update(_geometry_metadata(layout), scene=deepcopy(layout["scene"]),
        model_xml_sha256=digest, physical_validated=False, mjx_validated=False, native_steps=0,
        source_bank=str(SOURCE_BANK.relative_to(ROOT)), source_bank_sha256=source_hash)
    layout.update(model_sha256=digest, profile_sha256=_digest(profile.to_dict()))
    bank = dict(schema="stage1_pose_bank_v1", fixture=FIXTURE, model_xml_sha256=digest,
        physical_parameters=profile.to_dict(), fixture_metadata=metadata, layout=layout,
        source_bank=metadata["source_bank"], source_bank_sha256=source_hash,
        controller=dict(reference_velocity_scale=0, action_scale=.25, feedforward_mode="measured",
            allocation_period_intervals=50, nominal_feet_fraction=.8, action_mode="motor_rates"),
        reward=dict(id="rest_v1", upper_scale=.1, all_scale=1.,
            pelvis_goal_z=original["layout_goal_pelvis_z"], reach_s=4.),
        starts=[], candidates=[], rejected=[], physical_qualified=False,
        stage2_task_qualifications=deepcopy(layout["stage2_task_qualifications"]),
        source="Pinned cold foundation; independent static admission, unoptimized PPO starts only")
    rules = contract()["authoring"]
    invocation_cap = min(64, rules["optimizer_invocation_cap"])
    reserve = max(90., rules["headroom_reserve_s"])
    used = 0

    def before_optimizer():
        nonlocal used
        budget.check()
        if (budget.job["runtime_cap_s"] - (time.clock_gettime(time.CLOCK_BOOTTIME)
                - budget._started_clock) <= reserve):
            raise _AuthoringStopped(f"Authoring headroom reserve ({reserve:g} seconds)")
        if budget.actual["optimizer_updates"] >= min(invocation_cap, budget.job["quota"]["optimizer_updates"]):
            raise _AuthoringStopped("Authoring optimizer invocation quota exhausted")
        budget.charge("optimizer_updates")
        used += 1

    original_model, _, original_scene, _, seed, _ = legacy.make_fixture(source)
    root, frames = reference_frames(original_model, seed)
    shifted = {}
    for limb, cold in frames.items():
        if anchor:
            shifted[limb] = cold
            continue
        old_geometry = canonical_geometry(original_scene.region(original_scene.start_configuration[limb]))
        new_geometry = canonical_geometry(scene.region(scene.start_configuration[limb]))
        old = old_geometry.hand_frame if limb.is_hand else old_geometry.foot_frame
        new = new_geometry.hand_frame if limb.is_hand else new_geometry.foot_frame
        transform = np.asarray(new.rotation) @ np.asarray(old.rotation).T
        # Carry the cold toe offset and 1 um compression as geometry, not load tuning.
        position = np.asarray(new.position) + transform @ (np.asarray(cold.position) - old.position)
        rotation = transform @ np.asarray(cold.rotation)
        shifted[limb] = Frame(tuple(position), tuple(map(tuple, rotation)))
    model = original_model if anchor else mujoco.MjModel.from_xml_string(metadata["mjcf_xml"])
    waist = {n: float(seed[int(original_model.joint(n).qposadr[0])])
             for n in ("waist_yaw", "waist_pitch", "waist_roll")}
    proposals = (("nominal", "train", rules["nominal_train_offsets_m"]),
                 ("offset", "train", rules["offset_train_offsets_m"]),
                 ("heldout", "heldout", rules["heldout_offsets_m"]))
    stopped = None
    for family, split, offsets in proposals:
        for dz in offsets:
            identity = "layout_" + family
            try:
                budget.check()
                if anchor and family == "nominal":
                    qpos = seed.copy()
                else:
                    before_optimizer()
                    solved = solve_whole_body_reference(model, scene, profile, seed, dict(scene.start_configuration),
                        root_target=Frame(tuple(np.asarray(root.position) + [0., 0., dz]), root.rotation),
                        waist_target=waist, support_frames=shifted, max_iterations=64, tolerance=1e-6)
                    if not solved.converged:
                        raise ValueError(solved.reason)
                    qpos = np.asarray(solved.qpos)
                entry = admit_pose(model, scene, profile, qpos, before_optimizer=before_optimizer)
                if anchor and family == "nominal" and not np.array_equal(entry["qpos"], seed):
                    raise ValueError("Admission changed the exact original cold nominal")
                if any(np.allclose(entry["qpos"], s["qpos"], rtol=0, atol=1e-12) for s in bank["starts"]):
                    raise ValueError("Independent pose duplicates an admitted start; not a new layout")
                bank["starts"].append(entry | dict(id=identity, split=split, family=family,
                    root_z_offset_m=dz, physical_validated=False, role="unoptimized_ppo_start"))
                if family == "nominal":
                    metadata["seed_qpos"] = list(entry["qpos"])
                break
            except _AuthoringStopped as error:
                stopped = str(error)
                bank["rejected"].append(dict(id=identity, split=split, root_z_offset_m=dz,
                    error=stopped, incomplete=True))
                break
            except ValueError as error:
                bank["rejected"].append(dict(id=identity, split=split, root_z_offset_m=dz,
                    error=str(error), details=getattr(error, "details", None)))
        if stopped:
            break
    budget.check()
    bank["authoring"] = dict(complete=len(bank["starts"]) == 3, optimizer_calls=used,
        invocation_cap=invocation_cap, headroom_reserve_s=reserve, stopped_reason=stopped,
        scope="Unoptimized initial poses only; all sustained Stage2 tasks remain unqualified")
    return bank
