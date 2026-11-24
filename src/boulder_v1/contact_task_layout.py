"""Eight-real-hold task worlds, independently versioned from the four-hold bench.

Import, contract reads, geometry proposals and MJCF string generation are pure.
Only author_bank/make_fixture load a backend. Neither integrates dynamics or
captures contacts: the existing climbing_model caller owns source capture via
factory=functools.partial(make_fixture, bank), fixture='symmetric_slope15'.
Main owns later campaign activation; this module never writes accounts/files.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np

from .contact_geometry import Frame, HAND_SITE_OFFSET, canonical_geometry
from .contact_task import LIMBS, _digest, _number, bind_task
from .mjcf_builder import build_mjcf
from .schema import Affordance, BoulderScene, ClimberProfile, ContactRegion, Limb, SourceType, WallSurface
from .weight_shift_curriculum import geometry_id

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / "configs/macro2_contact_task_layouts_v1.json"
FIXTURE = "symmetric_slope15"
SOURCE_HOLD_ORDER = ("left_hand", "left_foot", "right_hand", "right_foot")
TARGET_HOLD_ORDER = ("left_reach_target", "reach_target", "foot_target", "right_foot_target")
HOLD_ORDER = SOURCE_HOLD_ORDER + TARGET_HOLD_ORDER
TARGETS = dict(zip(LIMBS, TARGET_HOLD_ORDER))
LOCAL_HELDOUT = "local_reach_destination_holdout_v1"
LOCAL_HELDOUT_DEFINITION = dict(id=LOCAL_HELDOUT, partition="test", hand_span_scale=1.,
    hand_height_shift_m=0., hand_height_delta_m=0., foot_span_scale=1., foot_height_delta_m=0.,
    root_height_shift_m=0., hand_target_outward_m=.052, hand_target_up_m=.055,
    task_groups=["B_hand"])


def contract():
    return json.loads(CONTRACT.read_text())


def _scene(document):
    return BoulderScene(coordinate_system=document["coordinate_system"], scale=document["scale"],
        walls=tuple(WallSurface(**r) for r in document["walls"]),
        contact_regions=tuple(ContactRegion(**(r | dict(source_type=SourceType(r["source_type"]),
            affordances=frozenset(Affordance(a) for a in r["affordances"]))))
            for r in document["contact_regions"]),
        start_configuration={Limb(l): h for l, h in document["start_configuration"].items()},
        goal_regions=tuple(document["goal_regions"]), metadata=dict(document["metadata"]))


def _model_xml(scene, profile):
    tree = ET.fromstring(build_mjcf(scene, profile))
    tree.find("option").attrib.update(timestep="0.002", iterations="100", tolerance="1e-10")
    return ET.tostring(tree, encoding="unicode")


def _foundation():
    """Read/authenticate the fdbe cold bank, not a supervisor or actor459 bank."""
    rules = contract()["foundation"]
    path = ROOT / rules["source_bank"]
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != rules["source_bank_sha256"]:
        raise ValueError("Contact-task foundation source-bank pin mismatch")
    try:
        bank = json.loads(raw)
        metadata = bank["fixture_metadata"]
        profile = ClimberProfile("baseline")
        scene = metadata["scene"]
        xml = metadata["mjcf_xml"]
        digest = hashlib.sha256(xml.encode()).hexdigest()
        nominal = [s for s in bank["starts"] if s["id"] == FIXTURE + "_nominal"]
        if (bank["schema"] != "stage1_pose_bank_v1" or bank["fixture"] != FIXTURE
                or metadata["fixture"] != FIXTURE
                or tuple(r["id"] for r in scene["contact_regions"]) != SOURCE_HOLD_ORDER
                or scene["start_configuration"] != {l: l.lower() for l in LIMBS}
                or geometry_id(scene) != rules["geometry_id"]
                or digest != rules["model_xml_sha256"] or digest != bank["model_xml_sha256"]
                or digest != metadata["model_xml_sha256"]
                or bank["physical_parameters"] != profile.to_dict() or metadata["profile"] != profile.to_dict()
                or _model_xml(_scene(scene), profile) != xml
                or len(nominal) != 1 or nominal[0]["qpos"] != metadata["seed_qpos"]):
            raise ValueError("Contact-task foundation scene/XML/profile/nominal mismatch")
        _vector(metadata["seed_qpos"], 32)
        return bank, rules["source_bank_sha256"]
    except (KeyError, TypeError, OverflowError) as error:
        raise ValueError("Malformed contact-task foundation") from error


def layout_candidate(base_scene, layout_id="movement_anchor"):
    """Pure exact geometry proposal, with explicit left/right signs, no foot sort.

    The anchor's first four rows are byte-value-preserving copies. Other worlds
    change only declared source span/heights, not friction or rig. Hand targets
    are offset from actual canonical source anchors, then converted to centers so
    their front normal/depth is not counted twice. Foot boxes retain 15 degrees.
    """
    rules = contract()
    definition = (LOCAL_HELDOUT_DEFINITION if layout_id == LOCAL_HELDOUT else
        next((r for r in rules["layouts"] if r["id"] == layout_id), None))
    if definition is None:
        raise ValueError("Unknown fixed contact-task layout")
    if (geometry_id(base_scene) != rules["foundation"]["geometry_id"]
            or tuple(r["id"] for r in base_scene["contact_regions"]) != SOURCE_HOLD_ORDER
            or base_scene["start_configuration"] != {l: l.lower() for l in LIMBS}):
        raise ValueError("Require the pinned compact four-support foundation")
    scene = deepcopy(base_scene)
    rows = {r["id"]: r for r in scene["contact_regions"]}
    hand_mid = (rows["left_hand"]["position"][0] + rows["right_hand"]["position"][0]) / 2
    foot_mid = (rows["left_foot"]["position"][0] + rows["right_foot"]["position"][0]) / 2
    for limb in LIMBS:
        row = rows[scene["start_configuration"][limb]]
        sign = -1 if limb.startswith("LEFT") else 1
        if layout_id not in ("movement_anchor", LOCAL_HELDOUT):
            position = list(row["position"])
            if limb.endswith("HAND"):
                position[0] = hand_mid + definition["hand_span_scale"] * (position[0] - hand_mid)
                position[2] += definition["hand_height_shift_m"] - sign * definition["hand_height_delta_m"] / 2
            else:
                position[0] = foot_mid + definition["foot_span_scale"] * (position[0] - foot_mid)
                position[2] -= sign * definition["foot_height_delta_m"] / 2
            row["position"] = position
    sources = _scene(scene)
    for limb in LIMBS:
        region = sources.region(sources.start_configuration[Limb(limb)])
        target = deepcopy(rows[region.id])
        target["id"] = TARGETS[limb]
        sign = -1 if limb.startswith("LEFT") else 1
        if limb.endswith("HAND"):
            anchor = canonical_geometry(region).hand_frame.position
            radius = rules["targets"]["hand_radius_m"]
            delta = (sign * definition["hand_target_outward_m"], 0., definition["hand_target_up_m"])
            # HAND_SITE_OFFSET is already present in anchor; retain it exactly.
            target["position"] = [region.position[i] + delta[i] for i in range(3)]
            if radius != region.radius:
                target["position"] = [anchor[i] + delta[i] - (radius + HAND_SITE_OFFSET) * region.normal[i] for i in range(3)]
            target.update(radius=radius, half_size=None, affordances=["GRASP"])
        else:
            target["position"] = [region.position[0] + sign * rules["targets"]["foot_outward_m"],
                region.position[1], region.position[2] + rules["targets"]["foot_up_m"]]
            target.update(half_size=list(rules["targets"]["foot_half_size_m"]), affordances=["STEP"])
        scene["contact_regions"].append(target)
    bounds = rules["authored_bounds"]
    separation = abs(rows["left_foot"]["position"][0] - rows["right_foot"]["position"][0]) - 2 * bounds["shoe_half_width_m"]
    clearances = {}
    authored = _scene(scene)
    for hold in TARGET_HOLD_ORDER:
        region = authored.region(hold)
        geometry = canonical_geometry(region)
        extent = (region.radius if region.half_size is None else
            sum(abs(v) * h for v, h in zip(geometry.body_frame.rotation[0], region.half_size)))
        clearances[hold] = {limb: abs(region.position[0] - rows[limb.lower()]["position"][0])
            - extent - bounds["shoe_half_width_m"] for limb in LIMBS[2:]}
    target_separation = min(v for pair in clearances.values() for v in pair.values())
    if min(separation, target_separation) < bounds["minimum_initial_shoe_lateral_separation_m"]:
        raise ValueError("Authored initial shoe lateral envelope separation is below 25 mm")
    identity = geometry_id(scene)
    return dict(id=layout_id, partition=definition["partition"], geometry_id=identity, scene=scene,
        layout_metadata=dict(geometry_id=identity, source_hold_ids=list(SOURCE_HOLD_ORDER),
            target_hold_ids=list(TARGET_HOLD_ORDER), actual_regions=deepcopy(scene["contact_regions"]),
            walls=deepcopy(scene["walls"]), source_four_preserved=layout_id in ("movement_anchor", LOCAL_HELDOUT),
            initial_shoe_lateral_envelope_separation_m=separation,
            initial_target_shoe_lateral_separation_m=target_separation,
            target_initial_shoe_lateral_clearances_m=clearances,
            separation_scope=bounds["scope"], physical_qualified=False,
            hand_height_shift_m=definition["hand_height_shift_m"], foot_span_scale=definition["foot_span_scale"],
            root_height_shift_m=definition["root_height_shift_m"],
            task_groups=list(definition["task_groups"])))


def _vector(value, size):
    if type(value) is not list or len(value) != size or not all(_number(v) for v in value):
        raise ValueError(f"Require finite real JSON [{size}] coordinates")
    return np.asarray(value, dtype=float)


def _backend(author=False):
    """Lazy dependency boundary, replaced wholesale by inert tests."""
    import mujoco
    backend = SimpleNamespace(model=mujoco.MjModel.from_xml_string, data=mujoco.MjData)
    if author:
        from .natural_stance import admit_pose
        from .whole_body_motion import reference_frames
        from .whole_body_reference import solve_whole_body_reference
        backend.admit_pose = admit_pose
        backend.reference_frames = reference_frames
        backend.solve = solve_whole_body_reference
    return backend


def make_fixture(bank, profile=None):
    """Validate full provenance/scene/XML/profile before constructing fresh owners.

    Returns exactly (model, data, scene, physical, seed, metadata). No forward,
    solve, source capture or dynamics. Pass as the existing climbing_model factory.
    """
    if isinstance(bank, (str, Path)):
        bank = json.loads(Path(bank).read_text())
    if type(bank) is not dict:
        raise ValueError("Require a contact-task bank dictionary or path")
    try:
        source, source_hash = _foundation()
        layout, metadata = bank["layout"], deepcopy(bank["fixture_metadata"])
        candidate = layout_candidate(source["fixture_metadata"]["scene"], layout["id"])
        physical = ClimberProfile(**metadata["profile"])
        if (physical != ClimberProfile("baseline")
                or profile is not None and (not isinstance(profile, ClimberProfile) or profile != physical)):
            raise ValueError("Contact-task layouts require the exact baseline profile")
        scene = _scene(metadata["scene"])
        xml = _model_xml(scene, physical)
        digest = hashlib.sha256(xml.encode()).hexdigest()
        expected_layout = {k: candidate[k] for k in ("id", "partition", "geometry_id")}
        if (bank["schema"] != "contact_task_bank_v1" or bank["fixture"] != FIXTURE
                or metadata["fixture"] != FIXTURE or layout != expected_layout
                or metadata["scene"] != candidate["scene"] or metadata["layout_metadata"] != candidate["layout_metadata"]
                or metadata["mjcf_xml"] != xml or bank["model_xml_sha256"] != digest
                or metadata["model_xml_sha256"] != digest
                or metadata["profile_sha256"] != _digest(physical.to_dict())
                or bank["physical_parameters"] != physical.to_dict()
                or metadata["source_bank"] != contract()["foundation"]["source_bank"]
                or metadata["source_bank_sha256"] != source_hash
                or metadata["source_four"] != candidate["scene"]["contact_regions"][:4]
                or bank["controller"] != contract()["controller"]
                or bank["physical_qualified"] is not False
                or metadata["physical_validated"] is not False or metadata["native_steps"] != 0):
            raise ValueError("Contact-task bank full scene/XML/profile/hash binding mismatch")
        seed = _vector(metadata["seed_qpos"], 32)
        seen_ids, poses = set(), []
        nominal = []
        for start in bank["starts"]:
            pose = _vector(start["qpos"], 32)
            _vector(start["preload"], 25)
            _vector(start["stance_feedforward"], 25)
            if (type(start["id"]) is not str or not start["id"] or start["id"] in seen_ids
                    or start["contacts"] != metadata["scene"]["start_configuration"]
                    or start["split"] not in (("train", "heldout") if layout["partition"] == "train" else (layout["partition"],))
                    or start["physical_validated"] is not False or start["role"] != "unoptimized_ppo_start"
                    or start["physical_qualified"] is not False
                    or any(np.allclose(pose, p, rtol=0, atol=1e-12) for p in poses)):
                raise ValueError("Invalid, relabeled or duplicate contact-task start")
            seen_ids.add(start["id"])
            poses.append(pose)
            if start["family"] == "nominal":
                nominal.append(start)
        if len(nominal) != 1 or nominal[0]["qpos"] != metadata["seed_qpos"]:
            raise ValueError("Require exactly one admitted nominal source matching seed_qpos")
        if layout["id"] in ("movement_anchor", LOCAL_HELDOUT) and metadata["seed_qpos"] != source["fixture_metadata"]["seed_qpos"]:
            raise ValueError("Anchor must preserve the exact pinned cold nominal source")
        nominal_root = np.asarray(source["fixture_metadata"]["seed_qpos"][:3]) + [
            0., 0., candidate["layout_metadata"]["root_height_shift_m"]]
        if not np.array_equal(seed[:3], nominal_root):
            raise ValueError("Nominal cold root must match the declared layout root-height shift")
        expected_tasks = _tasks(metadata["scene"], layout, digest, _digest(physical.to_dict()))
        if bank["tasks"] != expected_tasks:
            raise ValueError("Contact-task bank task/geometry binding mismatch")
        backend = _backend()
        model = backend.model(xml)
        return model, backend.data(model), scene, physical, seed.copy(), metadata
    except (KeyError, TypeError, OverflowError) as error:
        raise ValueError("Malformed contact-task bank") from error


def _tasks(scene, layout, model_sha256, profile_sha256):
    """A/B/C/D are physical tasks; rest regions are frozen registry world goals.

    The rest center is the pinned foundation seed XYZ plus the declared layout
    root-height shift, not a per-start center. Offset starts must acquire that
    region. Movement tasks retain root freedom; no task prescribes a joint pose
    or body orientation.
    """
    result = []
    rules = contract()
    definition = (LOCAL_HELDOUT_DEFINITION if layout["id"] == LOCAL_HELDOUT else
        next(r for r in rules["layouts"] if r["id"] == layout["id"]))
    for family in rules["tasks"]:
        if family["id"] not in definition["task_groups"]:
            continue
        for moving in family.get("moving_limbs", [None]):
            source = deepcopy(scene["start_configuration"])
            desired = dict(source)
            if moving:
                desired[moving] = TARGETS[moving]
            region = deepcopy(family.get("root_region"))
            if region is not None:
                region["center_m3"][2] += definition["root_height_shift_m"]
            task = dict(schema="contact_task_v1", id=family["id"] + ("_" + moving.lower() if moving else ""),
                operation=family["operation"], moving_limb=moving, target_hold=TARGETS[moving] if moving else None,
                source_contacts=source, required_during=[l for l in LIMBS if l != moving], desired_after=desired,
                desired_force_ratio=1., stable_window_s=.5, target_tolerance_m=.01,
                root_region=region,
                target_landing_required=moving is not None, context=dict(geometry_id=layout["geometry_id"],
                    model_sha256=model_sha256, profile_sha256=profile_sha256))
            bound = bind_task(task, scene)
            result.append({k: v for k, v in bound.items() if k != "task_id"})
    return result


class _AuthoringStopped(RuntimeError):
    pass


def author_bank(c, budget):
    """Static authoring only; charge each IK, admission entry and internal prior.

    The unchanged anchor cold nominal is admitted without an IK rewrite. All
    other proposals start independently from that seed, with root height equal
    to foundation + layout shift + start offset, preserving cold END
    offsets/rotations via canonical source frames. Admission QPs supply motor
    feedforward estimates only, never applied forces or physical-success labels.
    """
    if (c.get("fixture", FIXTURE) != FIXTURE or type(c.get("candidate", 0)) is not int
            or c.get("candidate", 0) != 0 or c.get("layout_seed") is not None):
        raise ValueError("Require fixed symmetric_slope15 task layout, candidate 0, no randomization")
    budget.check()
    source, source_hash = _foundation()
    original = source["fixture_metadata"]
    candidate = layout_candidate(original["scene"], c.get("layout_id", "movement_anchor"))
    layout = {k: candidate[k] for k in ("id", "partition", "geometry_id")}
    scene, old_scene = _scene(candidate["scene"]), _scene(original["scene"])
    profile = ClimberProfile(**original["profile"])
    xml = _model_xml(scene, profile)
    digest = hashlib.sha256(xml.encode()).hexdigest()
    seed = _vector(original["seed_qpos"], 32)
    metadata = dict(fixture=FIXTURE, scene=deepcopy(candidate["scene"]), profile=profile.to_dict(),
        mjcf_xml=xml, model_xml_sha256=digest, profile_sha256=_digest(profile.to_dict()),
        seed_qpos=seed.tolist(), source_bank=contract()["foundation"]["source_bank"], source_bank_sha256=source_hash,
        source_four=deepcopy(candidate["scene"]["contact_regions"][:4]), layout_metadata=candidate["layout_metadata"],
        physical_validated=False, native_steps=0, source_capture_owner="existing climbing_model caller",
        force_scope="QP estimates are motor feedforward only, not physical success or applied reactions")
    bank = dict(schema="contact_task_bank_v1", fixture=FIXTURE, layout=layout,
        physical_parameters=profile.to_dict(), model_xml_sha256=digest, fixture_metadata=metadata,
        controller=deepcopy(contract()["controller"]), starts=[], rejected=[], physical_qualified=False,
        tasks=_tasks(candidate["scene"], layout, digest, _digest(profile.to_dict())))
    rules = contract()["authoring"]
    cap, reserve = min(64, rules["optimizer_invocation_cap"]), max(90., rules["headroom_reserve_s"])
    used = 0

    def before_optimizer():
        nonlocal used
        budget.check()
        remaining = budget.job["runtime_cap_s"] - (time.clock_gettime(time.CLOCK_BOOTTIME) - budget._started_clock)
        if remaining <= reserve:
            raise _AuthoringStopped("Authoring headroom reserve reached")
        if budget.actual["optimizer_updates"] >= min(cap, budget.job["quota"]["optimizer_updates"]):
            raise _AuthoringStopped("Authoring optimizer invocation quota exhausted")
        budget.charge("optimizer_updates")
        used += 1

    backend = _backend(author=True)
    old_model, model = backend.model(original["mjcf_xml"]), backend.model(xml)
    root, frames = backend.reference_frames(old_model, seed)
    root_shift = candidate["layout_metadata"]["root_height_shift_m"]
    shifted = {}
    for limb, cold in frames.items():
        old = canonical_geometry(old_scene.region(old_scene.start_configuration[limb]))
        new = canonical_geometry(scene.region(scene.start_configuration[limb]))
        old, new = (old.hand_frame, new.hand_frame) if limb.is_hand else (old.foot_frame, new.foot_frame)
        transform = np.asarray(new.rotation) @ np.asarray(old.rotation).T
        shifted[limb] = cold if layout["id"] == "movement_anchor" else Frame(
            tuple(np.asarray(new.position) + transform @ (np.asarray(cold.position) - old.position)),
            tuple(map(tuple, transform @ np.asarray(cold.rotation))))
    waist = {n: float(seed[int(old_model.joint(n).qposadr[0])]) for n in ("waist_yaw", "waist_pitch", "waist_roll")}
    proposals = (("nominal", "train", rules["nominal_offsets_m"]),
                  ("offset", "train", rules["offset_train_offsets_m"]),
                  ("heldout", "heldout", rules["heldout_offsets_m"]))
    stopped = None
    for family, split, offsets in proposals:
        split = split if layout["partition"] == "train" else layout["partition"]
        for dz in offsets:
            identity = layout["id"] + "_" + family
            try:
                budget.check()
                if layout["id"] == "movement_anchor" and family == "nominal":
                    qpos = seed.copy()
                else:
                    before_optimizer()
                    solved = backend.solve(model, scene, profile, seed.copy(), dict(scene.start_configuration),
                        root_target=Frame(tuple(np.asarray(root.position) + [0., 0., root_shift + dz]), root.rotation),
                        waist_target=waist, support_frames=shifted, max_iterations=64, tolerance=1e-6)
                    if not solved.converged:
                        raise ValueError(solved.reason)
                    qpos = np.asarray(solved.qpos)
                before_optimizer()
                entry = backend.admit_pose(model, scene, profile, qpos, before_optimizer=before_optimizer)
                pose = _vector(entry["qpos"], 32)
                if layout["id"] == "movement_anchor" and family == "nominal" and not np.array_equal(pose, seed):
                    raise ValueError("Admission changed the exact pinned cold nominal")
                if any(np.allclose(pose, s["qpos"], rtol=0, atol=1e-12) for s in bank["starts"]):
                    raise ValueError("Independent pose duplicates an admitted start")
                bank["starts"].append(entry | dict(id=identity, split=split, family=family, root_z_offset_m=dz,
                    physical_validated=False, physical_qualified=False, role="unoptimized_ppo_start"))
                if family == "nominal":
                    metadata["seed_qpos"] = pose.tolist()
                break
            except _AuthoringStopped as error:
                stopped = str(error)
                bank["rejected"].append(dict(id=identity, split=split, root_z_offset_m=dz, error=stopped, incomplete=True))
                break
            except ValueError as error:
                bank["rejected"].append(dict(id=identity, split=split, root_z_offset_m=dz,
                    error=str(error), details=getattr(error, "details", None)))
        if stopped:
            break
    budget.check()
    bank["authoring"] = dict(complete=len(bank["starts"]) == 3, optimizer_calls=used,
        invocation_cap=cap, headroom_reserve_s=reserve, stopped_reason=stopped,
        admitted_starts=len(bank["starts"]), rejected_attempts=len(bank["rejected"]),
        scope="Static initial poses only; no integration, physical success or campaign activation")
    return bank
