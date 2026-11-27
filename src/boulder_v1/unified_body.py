"""Track A and two opt-in body variants, without a new contact controller."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from numbers import Real
from types import MappingProxyType
import xml.etree.ElementTree as ET

import numpy as np

from .mjcf_builder import END_EFFECTOR_SITES, build_mjcf
from .schema import BoulderScene, ClimberProfile, Limb


class Variant(str, Enum):
    TRACK_A = "track-a-v1"
    BODY = "body-v1"
    DIRECTIONAL = "directional-v1"


_SIDES = ("left", "right")
FOREARM_TWIST_JOINTS = tuple(f"{side}_forearm_twist" for side in _SIDES)
DIRECTIONAL_CAPTURE_SITES = MappingProxyType({
    Limb.LEFT_HAND: "left_capture_site", Limb.RIGHT_HAND: "right_capture_site",
})

# Numerical support bounds for this proxy, not a human-population envelope.
_PROFILE_BOUNDS = {
    "torso_length": (.40, .85), "shoulder_width": (.28, .56), "hip_width": (.18, .42),
    "upper_arm_length": (.20, .48), "forearm_length": (.16, .40),
    "thigh_length": (.28, .60), "shin_length": (.28, .60), "total_mass": (40., 120.),
}
_CAPABILITY_BOUNDS = {"rom_scale": (.6, 1.1), "strength_scale": (.25, 2.),
                      "grip_capacity": (50., 1500.), "grip_fatigue_rate": (0., 1.),
                      "grip_recovery_rate": (0., 1.)}

# de Leva (1996)-inspired fractions as used in teammate a9c6587. The chest
# includes the shoulder yoke and the head includes Track A's neck geometry.
_TRUNK_FRACTIONS = {"pelvis": .1117, "abdomen": .1633, "chest": .1596, "head": .0694}
_LIMB_FRACTIONS = {
    "upper_arm": .0271, "forearm": .0162, "hand": .0061,
    "thigh": .1416, "shin": .0433, "foot": .0137,
}


@dataclass(frozen=True)
class BodyProfile:
    """Morphology in metres and kg, initialized from teammate commit a9c6587.

    Torso length uses Track A's torso scaling convention; hip width is an
    outer width (hip joints are spaced at 85% of it). Optional explicit
    self-contact pairs are pairs of Track A collider geom names. They do not
    disable the stock implicit collisions for any other pair.
    """

    name: str = "baseline"
    torso_length: float = .645
    shoulder_width: float = .40
    hip_width: float = .22
    upper_arm_length: float = .325
    forearm_length: float = .255
    thigh_length: float = .43
    shin_length: float = .43
    total_mass: float = 70.
    self_collision_pairs: tuple[tuple[str, str], ...] = ()
    rom_scale: float = 1.
    strength_scale: float = 1.
    grip_capacity: float = 850.
    grip_fatigue_rate: float = .01
    grip_recovery_rate: float = .05

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Body profile name must be a nonempty string")
        for field, (lo, hi) in (_PROFILE_BOUNDS | _CAPABILITY_BOUNDS).items():
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, Real) or not lo <= value <= hi:
                raise ValueError(f"{field} must be in [{lo}, {hi}]")
        seen = set()
        if not isinstance(self.self_collision_pairs, tuple):
            raise ValueError("self_collision_pairs must be a tuple of geom-name pairs")
        for pair in self.self_collision_pairs:
            if (not isinstance(pair, tuple) or len(pair) != 2
                    or any(not isinstance(name, str) or not name.strip() for name in pair)):
                raise ValueError("Each self-collision pair must contain two geom names")
            key = frozenset(pair)
            if len(key) != 2 or key in seen:
                raise ValueError("Self-collision pairs must be distinct and cannot pair a geom with itself")
            seen.add(key)


def _limb_preset(name: str, scale: float) -> BodyProfile:
    baseline = BodyProfile()
    return replace(baseline, name=name, **{
        f"{segment}_length": getattr(baseline, f"{segment}_length") * scale
        for segment in ("upper_arm", "forearm", "thigh", "shin")
    })


BODY_PROFILES = MappingProxyType({
    "baseline": BodyProfile(),
    "short_limbs": _limb_preset("short_limbs", .95),
    "long_limbs": _limb_preset("long_limbs", 1.05),
})


def _add_self_collision_pairs(contact: ET.Element, climber: ET.Element,
                              pairs: tuple[tuple[str, str], ...]) -> None:
    # Explicit MJCF pairs can bypass normal filtering; reject visual geoms,
    # existing exclusions, and pairs on the same or immediately adjacent welds.
    parents = {child: parent for parent in climber.iter("body") for child in parent.findall("body")}
    owners = {geom.attrib["name"]: body for body in climber.iter("body")
              for geom in body.findall("geom") if int(geom.get("contype", "1")) != 0}
    excluded = {frozenset((e.attrib["body1"], e.attrib["body2"])) for e in contact.findall("exclude")}

    def weld(body: ET.Element) -> ET.Element:
        while body in parents and body.find("joint") is None:
            body = parents[body]
        return body

    for first, second in pairs:
        if first not in owners or second not in owners:
            raise ValueError("Self-collision pairs must name two Track A body colliders")
        a, b = owners[first], owners[second]
        wa, wb = weld(a), weld(b)
        if (wa is wb or (wa in parents and weld(parents[wa]) is wb)
                or (wb in parents and weld(parents[wb]) is wa)
                or frozenset((a.attrib["name"], b.attrib["name"])) in excluded):
            raise ValueError("Self-collision pairs must be nonadjacent and not excluded by Track A")
        ET.SubElement(contact, "pair", geom1=first, geom2=second, condim="3")


def build_unified_mjcf(scene: BoulderScene, variant: Variant | str = Variant.TRACK_A,
                       profile: BodyProfile | ClimberProfile | None = None) -> str:
    """Build per-scene MJCF, keeping default Track A byte-for-byte unchanged.

    A accepts an optional original ClimberProfile. B and C accept a BodyProfile
    and retain the physical Track A contact settings and legacy attachment sites.
    C only adds capture frames for a directional consumer; nothing here changes
    grasp activation rules or installs teammate contact/fatigue logic.
    """
    variant = Variant(variant)
    if variant is Variant.TRACK_A:
        if profile is not None and not isinstance(profile, ClimberProfile):
            raise TypeError("track-a-v1 expects a ClimberProfile or None")
        return build_mjcf(scene, ClimberProfile("baseline") if profile is None else profile)

    if profile is None:
        profile = BODY_PROFILES["baseline"]
    if not isinstance(profile, BodyProfile):
        raise TypeError(f"{variant.value} expects a BodyProfile or None")
    dimensions = {field: getattr(profile, field) for field in _PROFILE_BOUNDS if field != "total_mass"}
    xml = build_mjcf(scene, ClimberProfile(profile.name, **dimensions, rom_scale=profile.rom_scale,
                                          strength_scale=profile.strength_scale))
    tree = ET.fromstring(xml, parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    tree.set("model", f"boulder_{variant.value}_{profile.name}")
    climber = tree.find("./worldbody/body[@name='climber_root'][freejoint]")
    bodies = {body.attrib["name"]: body for body in climber.iter("body")}
    fractions = _TRUNK_FRACTIONS | {f"{side}_{segment}": fraction for side in _SIDES
                                   for segment, fraction in _LIMB_FRACTIONS.items()}

    # Allocate each segment's mass without changing its Track A inertia shape
    # or collider. Preserve the neck/head split and scale existing inertia tensors
    # with mass; MuJoCo infers the remaining inertias from the unmodified proxies.
    for name, fraction in fractions.items():
        body = bodies[name]
        geoms = [g for g in body.findall("geom") if float(g.attrib["mass"]) > 0]
        mass = profile.total_mass * fraction
        scale = mass / sum(float(g.attrib["mass"]) for g in geoms)
        for geom in geoms:
            geom.set("mass", str(float(geom.attrib["mass"]) * scale))
        inertial = body.find("inertial")
        if inertial is not None:
            inertial.set("mass", str(mass))
            diagonal = inertial.attrib["diaginertia"].split()
            inertial.set("diaginertia", " ".join(str(float(v) * scale) for v in diagonal))

    actuator = tree.find("actuator")
    for side, twist in zip(_SIDES, FOREARM_TWIST_JOINTS):
        forearm = bodies[f"{side}_forearm"]
        elbow = forearm.find(f"joint[@name='{side}_elbow']")
        forearm.insert(list(forearm).index(elbow) + 1, ET.Element(
            "joint", name=twist, type="hinge", axis="0 0 1",
            range=f"{-85 * profile.rom_scale:g} {85 * profile.rom_scale:g}", damping="1"))
        # Append so the original 25 actuator indices do not move.
        ET.SubElement(actuator, "motor", name=f"act_{twist}", joint=twist,
                      ctrllimited="true", ctrlrange="-1 1", gear=f"{20 * profile.strength_scale:g}")

        hand, foot = bodies[f"{side}_hand"], bodies[f"{side}_foot"]
        for body, segment, axis, sign, label in (
            (hand, "hand", 0, 1 if side == "left" else -1, "palm"),
            (foot, "foot", 2, -1, "sole"),
        ):
            collider = body.find(f"geom[@name='{side}_{segment}_geom']")
            pos = [float(v) for v in collider.attrib["pos"].split()]
            pos[axis] += sign * float(collider.attrib["size"].split()[axis])
            normal = [0, 0, 0]
            normal[axis] = sign
            ET.SubElement(body, "site", name=f"{side}_{label}", size="0.01", rgba="0 0 0 0",
                          pos=" ".join(map(str, pos)), zaxis=" ".join(map(str, normal)))

        if variant is Variant.DIRECTIONAL:
            limb = Limb(f"{side.upper()}_HAND")
            original = hand.find(f"site[@name='{END_EFFECTOR_SITES[limb]}']")
            # Preserve the Track A anchor, exposing its -Z approach as site +Z.
            ET.SubElement(hand, "site", name=DIRECTIONAL_CAPTURE_SITES[limb], pos=original.attrib["pos"],
                          xyaxes="1 0 0 0 -1 0", size="0.01", rgba="0 0 0 0")

    if profile.self_collision_pairs:
        _add_self_collision_pairs(tree.find("contact"), climber, profile.self_collision_pairs)
    return ET.tostring(tree, encoding="unicode")


def map_qpos(source_model, target_model, qpos) -> np.ndarray:
    """Copy shared named joint coordinates (including the free root).

    Target-only joints retain qpos0, source-only joints are dropped. No clipping,
    re-posing, or contact retargeting is performed across different morphologies.
    """
    values = np.asarray(qpos, dtype=float)
    if values.shape != (source_model.nq,) or not np.isfinite(values).all():
        raise ValueError("qpos must contain source_model.nq finite coordinates")

    def coordinates(model):
        spans = zip(model.jnt_qposadr, (*model.jnt_qposadr[1:], model.nq))
        return {name: (model.jnt_type[i], slice(start, end))
                for i, (start, end) in enumerate(spans) if (name := model.joint(i).name)}

    src = coordinates(source_model)
    mapped = target_model.qpos0.copy()
    for name, (kind, dest) in coordinates(target_model).items():
        if name in src:
            source_kind, origin = src[name]
            if source_kind != kind or origin.stop - origin.start != dest.stop - dest.start:
                raise ValueError(f"Incompatible qpos coordinate type for joint {name!r}")
            mapped[dest] = values[origin]
    return mapped


def measure_body(model) -> dict:
    """Measure the compiled Track A rig at neutral, in metres and kg.

    Height spans the shoe bottoms to the cranial collider. Arm span is the
    straight-arm collider span (geometric, not limited by shoulder ROM). Shin
    length excludes the stock ankle's fixed fore-aft offset.
    """
    import mujoco

    data = mujoco.MjData(model)
    mujoco.mj_fwdPosition(model, data)
    shoulder_width = float(data.body("right_upper_arm").xpos[0] - data.body("left_upper_arm").xpos[0])
    hip_joint_width = float(data.body("right_thigh").xpos[0] - data.body("left_thigh").xpos[0])
    lengths = {f"{segment}_length": float(-model.body(f"left_{child}").pos[2])
               for segment, child in (("upper_arm", "forearm"), ("forearm", "hand"),
                                      ("thigh", "shin"), ("shin", "foot"))}
    arm_reach = lengths["upper_arm_length"] + lengths["forearm_length"]
    hand = model.geom("left_hand_geom")
    arm_span = shoulder_width + 2 * (arm_reach - hand.pos[2] + hand.size[2])
    crown = data.geom("head_geom").xpos[2] + model.geom("head_geom").size[2]
    sole = data.geom("left_foot_geom").xpos[2] - model.geom("left_foot_geom").size[2]
    root_id = model.body("climber_root").id
    mass_matrix = np.empty((model.nv, model.nv))
    mujoco.mj_fullM(model, data, mass_matrix)
    smallest = float(np.linalg.eigvalsh(mass_matrix)[0])
    return dict(lengths, height=float(crown - sole), shoulder_width=shoulder_width,
                hip_joint_width=hip_joint_width, arm_span=float(arm_span), arm_reach=arm_reach,
                leg_reach=lengths["thigh_length"] + lengths["shin_length"],
                total_mass=float(model.body_subtreemass[root_id]),
                neutral_com_world_m=tuple(map(float, data.subtree_com[root_id])),
                mass_matrix_min_eigenvalue=smallest)
