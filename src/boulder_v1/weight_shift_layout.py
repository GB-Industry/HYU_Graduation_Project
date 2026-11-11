"""Fixed Stage2 layout fixtures and bounded, independently admitted pose banks.

Only a proven worker may call author_bank: it performs Native scratch solves and
static admission, never integration. Neither a resting foundation nor a new
admitted pose bank qualifies Stage2 holding, unloading, or layout generalization.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .contact_geometry import Frame
from .mjcf_builder import build_mjcf
from .natural_stance import admit_pose
from .schema import Affordance, BoulderScene, ClimberProfile, ContactRegion, Limb, SourceType, WallSurface
from .weight_shift_curriculum import assert_layout_split, contract, geometry_id, layout_candidate
from .whole_body_motion import reference_frames
from .whole_body_reference import solve_whole_body_reference

ROOT = Path(__file__).resolve().parents[2]
AUTH = ROOT / "configs/macro2_weight_shift_stage2_authorization_v1.json"
SOURCE_BANK = ROOT / "outputs/macro2-natural-rest-v1/fdbe6b3ed7284014ad9371d9250c0781/bank.json"
FIXTURE = "symmetric_slope15"
HOLD_ORDER = ("left_hand", "left_foot", "right_hand", "right_foot")
FOOT_TANGENT_OFFSETS_M = (0., -.025, -.04)


def _scene(document):
    return BoulderScene(coordinate_system=document["coordinate_system"], scale=document["scale"],
        walls=tuple(WallSurface(**row) for row in document["walls"]),
        contact_regions=tuple(ContactRegion(**(row | dict(source_type=SourceType(row["source_type"]),
            affordances=frozenset(Affordance(a) for a in row["affordances"]))))
            for row in document["contact_regions"]),
        start_configuration={Limb(l): h for l, h in document["start_configuration"].items()},
        goal_regions=tuple(document["goal_regions"]), metadata=dict(document["metadata"]))


def _foundation():
    """Read only the immutable bank, authenticated by the current Stage2 pins."""
    rules = contract()["foundation"]
    pins = json.loads(AUTH.read_text())["old_account_sha256"]
    raw = SOURCE_BANK.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if (str(SOURCE_BANK.relative_to(ROOT)) != rules["source_bank"]
            or digest != rules["source_bank_sha256"] or digest != pins.get(str(SOURCE_BANK))):
        raise ValueError("Stage2 foundation source-bank pin mismatch")
    source = json.loads(raw)
    metadata = source["fixture_metadata"]
    xml_hash = hashlib.sha256(metadata["mjcf_xml"].encode()).hexdigest()
    if (source["schema"] != "stage1_pose_bank_v1" or source["fixture"] != FIXTURE
            or metadata["fixture"] != FIXTURE or geometry_id(metadata["scene"]) != rules["geometry_id"]
            or xml_hash != source["model_xml_sha256"] or xml_hash != metadata["model_xml_sha256"]
            or xml_hash != pins.get(str(SOURCE_BANK.with_name("model.xml")))
            or source["physical_parameters"] != metadata["profile"]
            or metadata["profile"] != ClimberProfile("baseline").to_dict()):
        raise ValueError("Stage2 foundation model/scene/profile binding mismatch")
    nominal = [s for s in source["starts"] if s["id"] == FIXTURE + "_nominal"]
    if len(nominal) != 1 or nominal[0]["qpos"] != metadata["seed_qpos"]:
        raise ValueError("Stage2 foundation requires the exact original nominal source")
    return source, digest


def make_fixture(bank, profile=None):
    """Compile the bank's exact XML into a fresh owner; no retargeting or admission.

    Suitable for functools.partial(make_fixture, bank) as a constructor factory.
    Scene, profile, seed, and metadata are detached from the caller's document.
    Only the unchanged baseline profile is supported for these fixed layouts.
    """
    if isinstance(bank, (str, Path)):
        bank = json.loads(Path(bank).read_text())
    if not isinstance(bank, dict):
        raise ValueError("Require a fixed-layout pose-bank dictionary or Path")
    metadata = deepcopy(bank["fixture_metadata"])
    physical = ClimberProfile(**metadata["profile"])
    if (physical.to_dict() != ClimberProfile("baseline").to_dict()
            or profile is not None and (not isinstance(profile, ClimberProfile) or profile != physical)):
        raise ValueError("Fixed layouts require the exact baseline profile")
    xml = metadata["mjcf_xml"]
    digest = hashlib.sha256(xml.encode()).hexdigest()
    if (bank.get("schema") != "stage1_pose_bank_v1" or bank.get("fixture") != FIXTURE
            or metadata.get("fixture") != FIXTURE or digest != bank.get("model_xml_sha256")
            or digest != metadata.get("model_xml_sha256") or bank.get("physical_parameters") != physical.to_dict()):
        raise ValueError("Fixed-layout bank model/profile identity mismatch")
    scene = _scene(metadata["scene"])
    if (tuple(r.id for r in scene.contact_regions) != HOLD_ORDER
            or dict(scene.start_configuration) != {l: l.value.lower() for l in Limb}):
        raise ValueError("Fixed-layout ordered four-hold identity mismatch")
    if "layout" in bank:
        layout = deepcopy(bank["layout"])
        assert_layout_split([layout])
        if (layout["scene"] != metadata["scene"] or geometry_id(scene.to_dict()) != layout["geometry_id"]
                or layout["model_sha256"] != digest
                or layout["profile_sha256"] != hashlib.sha256(json.dumps(physical.to_dict(), sort_keys=True,
                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()):
            raise ValueError("Fixed-layout scene/model/profile binding mismatch")
    seed = np.asarray(metadata["seed_qpos"])
    if seed.shape != (32,) or seed.dtype.kind not in "fi" or not np.isfinite(seed).all():
        raise ValueError("Fixed layout requires a finite real [32] nominal source")
    model = mujoco.MjModel.from_xml_string(xml)
    return model, mujoco.MjData(model), scene, physical, seed.astype(float, copy=True), metadata


class _AuthoringStopped(RuntimeError):
    pass


def author_bank(config, budget):
    """Worker-only geometry authoring, metering every IK and support-prior call.

    layout_id selects a declared region center. An explicit layout_seed optionally
    selects its bounded randomized child; policy seed never silently changes holds.
    candidate 0/1/2 selects foot END placement 0/-0.025/-0.04 m along cold shoe
    local +Y. This is posture variation on the same holds, not a new layout.
    Rejected solves/priors stay diagnostic, not trajectory or action labels.
    """
    if config.get("fixture", FIXTURE) != FIXTURE:
        raise ValueError("Stage2 layouts require the symmetric_slope15 foundation")
    candidate = config.get("candidate", 0)
    if type(candidate) is not int or not 0 <= candidate < len(FOOT_TANGENT_OFFSETS_M):
        raise ValueError("Foot placement candidate must be 0, 1 or 2")
    foot_offset = FOOT_TANGENT_OFFSETS_M[candidate]
    budget.check()
    source, source_hash = _foundation()
    original = source["fixture_metadata"]
    layout = layout_candidate(original["scene"], config.get("layout_id", "anchor15"), seed=config.get("layout_seed"))
    assert_layout_split([layout])
    metadata = deepcopy(original)
    scene = _scene(layout["scene"])
    profile = ClimberProfile(**original["profile"])
    anchor = layout["scene"] == original["scene"]
    if not anchor:
        tree = ET.fromstring(build_mjcf(scene, profile))
        tree.find("option").attrib.update(timestep="0.002", iterations="100", tolerance="1e-10")
        metadata["mjcf_xml"] = ET.tostring(tree, encoding="unicode")
    digest = hashlib.sha256(metadata["mjcf_xml"].encode()).hexdigest()
    metadata.update(scene=deepcopy(layout["scene"]), model_xml_sha256=digest,
        physical_validated=False, native_steps=0, source_bank=str(SOURCE_BANK.relative_to(ROOT)),
        source_bank_sha256=source_hash, source_foot_tangent_offset_m=foot_offset)
    layout.update(model_sha256=digest, profile_sha256=hashlib.sha256(json.dumps(profile.to_dict(),
        sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest())
    bank = dict(schema="stage1_pose_bank_v1", fixture=FIXTURE, model_xml_sha256=digest,
        physical_parameters=profile.to_dict(), fixture_metadata=metadata, layout=layout,
        source_bank=metadata["source_bank"], source_bank_sha256=source_hash,
        source_foot_tangent_offset_m=foot_offset,
        controller=dict(reference_velocity_scale=0, action_scale=.25, feedforward_mode="measured",
            allocation_period_intervals=50, nominal_feet_fraction=.8, action_mode="motor_rates"),
        reward=dict(id="rest_v1", upper_scale=.1, all_scale=1.,
            pelvis_goal_z=original["layout_goal_pelvis_z"], reach_s=4.),
        starts=[], candidates=[], rejected=[], physical_qualified=False,
        source="Pinned cold foundation; independent static geometry/capture/startup admission only, no trajectory or action labels")
    used = 0

    def before_optimizer():
        nonlocal used
        budget.check()
        if budget.job["runtime_cap_s"] - (time.clock_gettime(time.CLOCK_BOOTTIME) - budget._started_clock) <= 90.:
            raise _AuthoringStopped("Authoring headroom reserve (90 seconds)")
        if budget.actual["optimizer_updates"] >= min(64, budget.job["quota"]["optimizer_updates"]):
            raise _AuthoringStopped("Authoring optimizer invocation quota exhausted")
        budget.charge("optimizer_updates")
        used += 1

    # The original model owns cold END frames, including toe offset/compression.
    original_model, _, original_scene, _, seed, _ = make_fixture(source)
    root, frames = reference_frames(original_model, seed)
    shifted = {}
    for limb, frame in frames.items():
        hold = original_scene.start_configuration[limb]
        delta = np.asarray(scene.region(hold).position) - original_scene.region(hold).position
        if limb.is_foot:
            delta = delta + foot_offset * np.asarray(frame.rotation)[:, 1]
        shifted[limb] = Frame(tuple(np.asarray(frame.position) + delta), frame.rotation)
    model = original_model if anchor else mujoco.MjModel.from_xml_string(metadata["mjcf_xml"])
    waist = {n: float(seed[int(original_model.joint(n).qposadr[0])])
             for n in ("waist_yaw", "waist_pitch", "waist_roll")}
    proposals = (("nominal", "train", (0.,)), ("offset", "train", (.02, .015, .01)),
                 ("heldout", "heldout", (.03, .04, .05)))
    stopped = None
    for family, split, offsets in proposals:
        for dz in offsets:
            identity = "layout_" + family
            try:
                budget.check()
                if anchor and foot_offset == 0. and family == "nominal":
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
                if any(np.allclose(entry["qpos"], s["qpos"], rtol=0, atol=1e-12) for s in bank["starts"]):
                    raise ValueError("Independent pose duplicates an already admitted start")
                bank["starts"].append(entry | dict(id=identity, split=split, family=family, root_z_offset_m=dz))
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
        invocation_cap=64, headroom_reserve_s=90., stopped_reason=stopped,
        scope="Unoptimized initial poses only; sustained Stage2 physics remains unqualified")
    return bank
