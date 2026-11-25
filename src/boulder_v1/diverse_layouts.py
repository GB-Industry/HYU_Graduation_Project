"""Procedural H8 proposals and local-only Native admission, not the layout registry.

Geometry generation, MJCF construction and grouping never use a physics backend.
Only compile/admission and the optional, separate GPU factory call use engines.
"""
from copy import deepcopy
from dataclasses import asdict, replace
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import random
import re
import xml.etree.ElementTree as ET

import numpy as np

from . import contact_task_layout as h8
from .contact_geometry import Frame, canonical_geometry
from .contact_task import LIMBS, _digest, bind_task
from .resting_layouts import resting_scene
from .schema import ClimberProfile, Limb
from .weight_shift_curriculum import geometry_id

SCHEMA = "track_a_diverse_layouts_v1"
CONFIG = h8.ROOT / "configs/track_a_diverse_layouts_v1.json"
SPLITS = ("train", "validation", "test")
# Distances without units are in shoulder/hip widths, or arm/leg lengths.
DEFAULTS = dict(hand_span=1., foot_span=1., hand_raise=0., hand_step=0., foot_raise=0.,
    foot_step=0., hand_bias=0., foot_bias=0., foot_stagger=0., hand_yaw_deg=0.,
    foot_pitch_delta_deg=0., wall_angle_deg=0., hand_dst_side=.105, hand_dst_up=.07,
    foot_dst_side=.20, foot_dst_up=.073)
BOUNDS = dict(hand_span=(.72, 1.32), foot_span=(.72, 1.32), hand_raise=(-.10, .23),
    hand_step=(0., .23), foot_raise=(-.08, .22), foot_step=(0., .18),
    hand_bias=(-.3, .3), foot_bias=(-.3, .3), foot_stagger=(0., .05),
    hand_yaw_deg=(0., 16.), foot_pitch_delta_deg=(-7., 6.), wall_angle_deg=(-14., 16.),
    hand_dst_side=(.08, .25), hand_dst_up=(-.06, .18), foot_dst_side=(.19, .30),
    foot_dst_up=(.035, .20))
OPTIONAL_BOUNDS = dict(hand_dst_across=(0., .52), foot_dst_across=(0., .49))


def _json(value):
    return json.loads(json.dumps(value, allow_nan=False))


def _in(value, lo, hi):
    return type(value) in (int, float) and lo <= value <= hi


def _foundation_scene():
    # Same compact 15-degree treads as the cold Native seed, without loading it.
    scene = resting_scene("symmetric")
    c, s = math.cos(math.radians(15.)), math.sin(math.radians(15.))
    regions = []
    for r in scene.contact_regions:
        if r.half_size is not None:
            _, depth, half_z = r.half_size
            x, _, z = r.position
            r = replace(r, normal=(0., -c, -s), position=(x, -(depth*c+half_z*s), z+half_z-half_z*c))
        regions.append(r)
    return replace(scene, contact_regions=tuple(regions))


def proposals(config, *, split="train", families=(), samples=None):
    """Frozen family-level splits; seed draws are independent of order/count/filter."""
    if (config.get("schema") != SCHEMA or split not in SPLITS and split != "all"
            or type(config.get("seed")) is not int or not 0 <= config["seed"] < 2**32):
        raise ValueError("Require a diverse layout configuration, split and uint32 seed")
    samples = config["samples_per_family"] if samples is None else samples
    if type(samples) is not int or not 1 <= samples <= 64:
        raise ValueError("Require 1..64 samples per family")
    seen, result = set(), []
    for row in config["families"]:
        name, cohort, ranges = (row[k] for k in ("id", "split", "ranges"))
        if (not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", name)
                or name in seen or cohort not in SPLITS or not ranges):
            raise ValueError("Require each mechanical family to belong to exactly one split")
        seen.add(name)
        for key, interval in ranges.items():
            bounds = (BOUNDS | OPTIONAL_BOUNDS).get(key)
            if (bounds is None or not isinstance(interval, list) or len(interval) != 2
                    or not all(_in(x, *bounds) for x in interval) or interval[0] > interval[1]):
                raise ValueError(f"Invalid mechanical interval: {name}/{key}")
        if (split != "all" and cohort != split) or (families and name not in families):
            continue
        for index in range(samples):
            rng = random.Random(f"{SCHEMA}:{config['seed']}:{name}:{index}")
            knobs = DEFAULTS | {k: rng.uniform(*ranges[k]) for k in sorted(ranges)}
            result.append(propose(name, cohort, config["seed"], index, rng.choice((-1, 1)), knobs))
    if not result or set(families) - {row["family"] for row in result}:
        raise ValueError("Requested family is missing or outside the selected split")
    if len({row["geometry_id"] for row in result}) != len(result):
        raise ValueError("Duplicate physical geometry in proposal cohort")
    return result


def _normal(pitch, yaw=0.):
    p, y = map(math.radians, (pitch, yaw))
    return math.cos(p)*math.sin(y), -math.cos(p)*math.cos(y), -math.sin(p)


def _end(region, hand):
    geometry = canonical_geometry(region)
    return geometry.hand_frame if hand else geometry.foot_frame


def _place_end(region, position, hand):
    offset = np.asarray(_end(region, hand).position) - region.position
    return replace(region, position=tuple(np.asarray(position) - offset))


def propose(family, split, seed, index, chirality, knobs):
    """Author four real support holds and four distinct prospective holds.

    Wall angle is positive for overhang, negative for slab. Foot pitches are
    defined against the world (not the wall); the shoe contacts the box top.
    """
    return _generate(family, split, seed, index, chirality, knobs)[0]


def _generate(family, split, seed, index, chirality, knobs):
    if (not isinstance(family, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", family)
            or split not in SPLITS or type(seed) is not int or not 0 <= seed < 2**32
            or type(index) is not int or not 0 <= index < 64 or type(chirality) is not int
            or chirality not in (-1, 1) or not DEFAULTS.keys() <= knobs.keys()
            or not knobs.keys() <= (BOUNDS | OPTIONAL_BOUNDS).keys()
            or not all(_in(v, *(BOUNDS | OPTIONAL_BOUNDS)[k]) for k, v in knobs.items())):
        raise ValueError("Invalid diverse layout intent")
    base = _foundation_scene()
    profile = ClimberProfile("baseline")  # Scales the holds, never changes the rig.
    arm, leg = profile.arm_reach, profile.leg_reach
    angle = knobs["wall_angle_deg"]
    nx, ny, nz = _normal(angle)
    pivot_z = .95
    gradient = math.tan(math.radians(angle))
    wall = replace(base.walls[0], id="wall_diverse", normal=(nx, ny, nz),
        center=(0., (1.5-pivot_z)*-gradient - base.walls[0].size[1]/ny, 1.5))
    supports, destinations = {}, {}
    for limb in map(Limb, LIMBS):
        hand = limb.is_hand
        side = -1 if limb.value.startswith("LEFT") else 1
        handed = chirality * side
        prefix = "hand" if hand else "foot"
        width, length = (profile.shoulder_width, arm) if hand else (.85*profile.hip_width, leg)
        row = base.region(base.start_configuration[limb])
        end = np.asarray(_end(row, hand).position)
        end[0] = width * (side*knobs[prefix+"_span"]/2 + chirality*knobs[prefix+"_bias"])
        end[2] += length * (knobs[prefix+"_raise"] + handed*knobs[prefix+"_step"]/2)
        end[1] -= gradient * (end[2]-pivot_z)
        if not hand:
            end[1] -= leg * knobs["foot_stagger"] * (handed+1)/2
        normal = (_normal(angle, chirality*knobs["hand_yaw_deg"]) if hand else
                  _normal(15 + handed*knobs["foot_pitch_delta_deg"]))
        support = _place_end(replace(row, normal=normal), end, hand)
        supports[support.id] = support
        offset_x = side * length * knobs[prefix+"_dst_side"]
        offset_z = length * knobs[prefix+"_dst_up"] * (1 + .12*handed)
        across = knobs.get(prefix+"_dst_across", 0.)
        if across and handed > 0:
            offset_x = -side * length * across
        target = replace(support, id=h8.TARGETS[limb.value])
        destinations[target.id] = _place_end(target, end + (offset_x, -gradient*offset_z, offset_z), hand)
    regions = tuple((supports | destinations)[name] for name in h8.HOLD_ORDER)
    scene = replace(base, walls=(wall,), contact_regions=regions, goal_regions=h8.TARGET_HOLD_ORDER,
        metadata={"scope": "Procedural proposal only", "mechanical_family": family})
    scene_doc = _json(scene.to_dict())
    identity = geometry_id(scene_doc)
    hand_raise, foot_raise = knobs["hand_raise"]*arm, knobs["foot_raise"]*leg
    hand_l, hand_r, foot_l, foot_r = [_end(supports[l.lower()], l.endswith("HAND")) for l in LIMBS]
    hand_z = (hand_l.position[2]+hand_r.position[2])/2
    foot_z = (foot_l.position[2]+foot_r.position[2])/2
    # The cold arms are nearer full extension than the legs. Follow most of the
    # hand-depth shift on inclined walls, without solving or scoring any pose.
    root_shift = [chirality*(knobs["hand_bias"]*profile.shoulder_width + knobs["foot_bias"]*profile.hip_width)/2,
        -gradient*(.9*hand_z + .1*foot_z-pivot_z) - leg*knobs["foot_stagger"]/4,
        .75*hand_raise + .65*foot_raise]
    metrics = dict(hand_span_shoulder_width=(hand_r.position[0]-hand_l.position[0])/profile.shoulder_width,
        foot_span_hip_width=(foot_r.position[0]-foot_l.position[0])/profile.hip_width,
        hand_center_shoulder_width=(hand_r.position[0]+hand_l.position[0])/(2*profile.shoulder_width),
        foot_center_hip_width=(foot_r.position[0]+foot_l.position[0])/(2*profile.hip_width),
        signed_hand_height_difference_arm_reach=(hand_r.position[2]-hand_l.position[2])/arm,
        signed_foot_height_difference_leg_reach=(foot_r.position[2]-foot_l.position[2])/leg,
        min_source_foot_height_gain_leg_reach=knobs["foot_raise"]-knobs["foot_step"]/2,
        foot_depth_difference_m=foot_r.position[1]-foot_l.position[1], wall_angle_deg=angle,
        source_end_normals={l: list(_end(supports[l.lower()], l.endswith("HAND")).normal) for l in LIMBS},
        canonical_destination_displacements_m={l: (np.asarray(_end(destinations[h8.TARGETS[l]], l.endswith("HAND")).position)
            - _end(supports[l.lower()], l.endswith("HAND")).position).tolist() for l in LIMBS})
    intent = dict(family=family, split=split, seed=seed, index=index, chirality=chirality, knobs=deepcopy(knobs))
    candidate = dict(id=f"diverse_{family}_{seed}_{index:02d}", family=family, partition=split,
        geometry_id=identity, intent=intent, scene=scene_doc, root_shift_m=root_shift,
        support_geometry=metrics, physical_qualified=False)
    return candidate, scene


def _scene_xml(candidate, scene):
    wall, = scene.walls
    # The historical builder only takes axis-aligned walls. Rotate the actual
    # collidable wall body here, keeping the builder's exact contact parameters.
    flat = replace(scene, walls=(replace(wall, normal=(0., -1., 0.)),))
    profile = ClimberProfile("baseline")
    xml = ET.fromstring(h8._model_xml(flat, profile))
    angle = math.radians(candidate["intent"]["knobs"]["wall_angle_deg"])
    if angle:
        xml.find(f"./worldbody/body[@name='{wall.id}']").set("quat",
            f"{math.cos(angle/2):.17g} {math.sin(angle/2):.17g} 0 0")
    return profile, ET.tostring(xml, encoding="unicode")


def prepare_bank(candidate):
    """Return one not-yet-admitted H8 bank and its exact MJCF; no backend calls."""
    reconstructed, scene = _generate(**candidate["intent"])
    if candidate != reconstructed:
        raise ValueError("Diverse layout intent/geometry mismatch")
    physical, xml = _scene_xml(candidate, scene)
    scene_doc, profile = deepcopy(candidate["scene"]), physical.to_dict()
    model_hash, profile_hash = hashlib.sha256(xml.encode()).hexdigest(), _digest(profile)
    layout = {k: candidate[k] for k in ("id", "partition", "family", "geometry_id")}
    context = dict(geometry_id=layout["geometry_id"], model_sha256=model_hash, profile_sha256=profile_hash)
    source = scene_doc["start_configuration"]
    tasks = []
    for moving in (None, *LIMBS):
        target = h8.TARGETS.get(moving)
        task = dict(schema="contact_task_v1", id="support_rest" if moving is None else "transfer_"+moving.lower(),
            operation="rest" if moving is None else "transfer", moving_limb=moving, target_hold=target,
            source_contacts=source, required_during=[l for l in LIMBS if l != moving],
            desired_after=source if moving is None else source | {moving: target}, desired_force_ratio=1.,
            stable_window_s=.5, target_tolerance_m=.01, target_landing_required=moving is not None, context=context)
        tasks.append({k: v for k, v in bind_task(task, scene_doc).items() if k != "task_id"})
    identity = dict(fixture=h8.FIXTURE, scene=scene_doc, profile=profile, profile_sha256=profile_hash,
        mjcf_xml=xml, model_xml_sha256=model_hash, physical_validated=False, native_steps=0)
    return dict(schema="contact_task_bank_v1", fixture=h8.FIXTURE, diverse_intent=deepcopy(candidate["intent"]),
        layout=layout, physical_parameters=profile, model_xml_sha256=model_hash, fixture_metadata=identity,
        controller=h8.contract()["controller"], tasks=tasks, starts=[], physical_qualified=False)


def _compiled(bank, scene, physical):
    import mujoco
    model = mujoco.MjModel.from_xml_string(bank["fixture_metadata"]["mjcf_xml"])
    if (model.nq, model.nv, model.nu, model.neq, model.opt.timestep) != (32, 31, 25, 8, .002):
        raise ValueError("Require original H8 Native ABI")
    return model, mujoco.MjData(model), scene, physical


def admit_bank(candidate, bank, offsets, *, check=lambda: None):
    """Native whole-body reference and guarded source preload; integrates zero steps."""
    from .grasp import AttachmentStateError
    from .natural_stance import admit_pose
    from .whole_body_motion import reference_frames
    from .whole_body_reference import solve_whole_body_reference

    if (not isinstance(offsets, list) or not offsets or len(offsets) > 4 or offsets[0] != 0
            or not all(_in(z, -.06, .06) for z in offsets) or len(set(offsets)) != len(offsets)):
        raise ValueError("Require independent bounded root offsets with nominal first")
    if bank != prepare_bank(candidate):
        raise ValueError("Require a freshly prepared bank")
    source, source_hash = h8._foundation()
    cold = source["fixture_metadata"]
    old_scene = h8._scene(cold["scene"])
    if geometry_id(old_scene.to_dict()) != geometry_id(_foundation_scene().to_dict()):
        raise ValueError("Procedural foundation differs from the pinned cold source")
    seed = h8._vector(cold["seed_qpos"], 32)
    _, scene = _generate(**candidate["intent"])
    physical = ClimberProfile("baseline")
    bank["fixture_metadata"]["foundation_bank_sha256"] = source_hash
    model, _, _, _ = _compiled(bank, scene, physical)
    backend = h8._backend()
    old_model = backend.model(cold["mjcf_xml"])
    root, cold_ends = reference_frames(old_model, seed)
    frames = {}
    for limb, end in cold_ends.items():
        old = _end(old_scene.region(old_scene.start_configuration[limb]), limb.is_hand)
        new = _end(scene.region(scene.start_configuration[limb]), limb.is_hand)
        transform = np.asarray(new.rotation) @ np.asarray(old.rotation).T
        frames[limb] = Frame(tuple(np.asarray(new.position) + transform @ (np.asarray(end.position) - old.position)),
            tuple(map(tuple, transform @ np.asarray(end.rotation))))
    waist = {n: float(seed[int(model.joint(n).qposadr[0])]) for n in ("waist_yaw", "waist_pitch", "waist_roll")}
    for i, dz in enumerate(offsets):
        check()
        attempt = dict(id=f"{candidate['id']}_start{i}", root_z_offset_m=dz, ik=None, admission=None)
        bank.setdefault("static_attempts", []).append(attempt)
        position = np.asarray(root.position) + candidate["root_shift_m"] + (0., 0., dz)
        try:
            solved = solve_whole_body_reference(model, scene, physical, seed.copy(), dict(scene.start_configuration),
                root_target=Frame(tuple(position), root.rotation), waist_target=waist, support_frames=frames,
                max_iterations=64, tolerance=1e-6)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            attempt["ik"] = dict(converged=False, reason=str(exc))
            continue
        attempt["ik"] = dict(converged=bool(solved.converged), reason=solved.reason,
            iterations=solved.iterations, residuals=[asdict(r) for r in solved.residuals],
            collisions=[asdict(r) for r in solved.collisions])
        if not solved.converged:
            continue
        check()
        try:
            entry = admit_pose(model, scene, physical, solved.qpos, before_optimizer=check)
            if any(np.allclose(entry["qpos"], row["qpos"], atol=1e-12, rtol=0) for row in bank["starts"]):
                raise ValueError("Independent static pose duplicates an admitted start")
        except (ValueError, AttachmentStateError, FloatingPointError, np.linalg.LinAlgError) as exc:
            attempt["admission"] = dict(admitted=False, reason=str(exc), rejected_priors=getattr(exc, "details", None))
            continue
        attempt["admission"] = dict(admitted=True, reason=None, nominal_feet_fraction=entry["nominal_feet_fraction"],
            estimated_upper_effort=entry["estimated_upper_effort"], estimated_all_effort=entry["estimated_all_effort"])
        bank["starts"].append(entry | dict(id=attempt["id"], root_z_offset_m=dz, split=candidate["partition"],
            family="nominal" if i == 0 else "offset", physical_qualified=False))
    if bank["starts"]:
        bank["fixture_metadata"]["seed_qpos"] = bank["starts"][0]["qpos"]
    return bank


def make_fixture(bank, profile=None):
    """Explicit local Native/GPU factory; never registered or silently dispatched."""
    candidate, scene = _generate(**bank["diverse_intent"])
    expected = prepare_bank(candidate)
    metadata = bank["fixture_metadata"]
    physical = ClimberProfile("baseline")
    if (any(bank.get(k) != v for k, v in expected.items() if k not in ("starts", "fixture_metadata"))
            or any(metadata.get(k) != v for k, v in expected["fixture_metadata"].items())
            or profile is not None and profile != physical or not bank["starts"]
            or "contact_variant" in bank or "edge_probe" in bank
            or metadata["seed_qpos"] != bank["starts"][0]["qpos"]):
        raise ValueError("Require an unchanged diverse H8 bank with admitted starts")
    poses, ids = [], set()
    for row in bank["starts"]:
        q = h8._vector(row["qpos"], 32)
        for key in ("preload", "stance_feedforward"):
            h8._vector(row[key], 25)
        if (not isinstance(row["id"], str) or not row["id"] or row["id"] in ids
                or row["contacts"] != metadata["scene"]["start_configuration"] or row["split"] != candidate["partition"]
                or row["admission"] != dict(geometry_feasible=True, capture_admitted=True, startup_admissible=True, steps=0)
                or row["physical_validated"] is not False or row["physical_qualified"] is not False
                or any(np.allclose(q, old, atol=1e-12, rtol=0) for old in poses)):
            raise ValueError("Invalid diverse H8 source row")
        ids.add(row["id"])
        poses.append(q)
    return (*_compiled(bank, scene, physical), poses[0], deepcopy(metadata))


def geometry_groups(banks, split="train"):
    """One group per model; keep all admitted starts and all goals in that model."""
    if split not in SPLITS:
        raise ValueError("Require explicit curriculum split")
    groups, geometry_splits, family_splits, seen = [], {}, {}, set()
    for bank in banks:
        layout = bank["layout"]
        key, family, partition = (layout[k] for k in ("geometry_id", "family", "partition"))
        if (partition not in SPLITS or geometry_splits.setdefault(key, partition) != partition
                or family_splits.setdefault(family, partition) != partition):
            raise ValueError("A geometry or mechanical family crosses curriculum splits")
        if layout["partition"] != split or not bank["starts"]:
            continue
        if key in seen:
            raise ValueError("Duplicate geometry bank; store goals and starts together")
        seen.add(key)
        if any(row["split"] != split for row in bank["starts"]):
            raise ValueError("Start split disagrees with the geometry split")
        groups.append(dict(geometry_id=key, model_xml_sha256=bank["model_xml_sha256"], family=layout["family"],
            split=split, start_ids=[row["id"] for row in bank["starts"]], task_ids=[task["id"] for task in bank["tasks"]],
            target10_task_ids=[t["id"] for t in bank["tasks"] if t["moving_limb"] not in LIMBS[2:]]))
    return groups


def gpu_group_kwargs(bank, *, nworld, task_ids=None, training=False):
    """For Main: reuse one GpuContactTaskEnv for all listed worlds/resets.

    Tasks are constant by world. Repeat the selected task list round-robin;
    resets sample admitted starts independently. No per-world model batching or
    GPU qualification is implied. The caller owns model lifetime and execution.
    """
    if type(nworld) is not int or not 1 <= nworld <= 4096:
        raise ValueError("Invalid geometry-group world count")
    split = bank["layout"]["partition"]
    if training and split != "train" or not geometry_groups([bank], split=split):
        raise ValueError("Require admitted starts; validation/test geometry cannot train")
    by_id = {t["id"]: t for t in bank["tasks"]}
    ids = list(by_id) if task_ids is None else list(task_ids)
    if not ids or len(ids) > nworld or len(set(ids)) != len(ids) or set(ids) - by_id.keys():
        raise ValueError("Require unique known goals and at least one world per goal")
    return dict(nworld=nworld, bank=bank, tasks=[by_id[ids[i % len(ids)]] for i in range(nworld)],
        split=split, train_only=training, factory=partial(make_fixture, bank))
