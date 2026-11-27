"""Fixed Track A research candidates, not admitted starts or qualified routes."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
import math
from types import MappingProxyType
import xml.etree.ElementTree as ET

from .contact_task_layout import TARGETS
from .diverse_layouts import _foundation_scene
from .schema import BoulderScene, Limb, Vec3

__all__ = ["UNIFIED_LAYOUT_NAMES", "UnifiedLayout", "make_unified_layout", "build_layout_mjcf"]

PullCone = tuple[Vec3, float]


@dataclass(frozen=True)
class UnifiedLayout:
    """A scene and its unordered, limb-specific destination proposals.

    ``pull_local[hold_id]`` is (unit hand-on-hold direction, half-angle in
    degrees), in the compiled hold geom's frame: +X right, +Y into the hold,
    +Z projected up (``canonical_geometry(region).body_frame``). It is not a
    hold-on-hand reaction, a hand-site vector, or part of the friction model.
    Only handholds have pull cones. Scene starts are declarations, not measurements.
    """

    name: str
    scene: BoulderScene
    destinations: Mapping[Limb, str]
    pull_local: Mapping[str, PullCone]

    @property
    def physical_qualified(self) -> bool:
        return False


@dataclass(frozen=True)
class _Family:
    # (x, z) offsets in metres, in Limb order. Destinations are relative to
    # their corresponding support; inclination rotates the entire arrangement.
    destinations: tuple[tuple[float, float], ...]
    supports: tuple[tuple[float, float], ...] = ((0., 0.),) * len(Limb)
    wall_pitch_deg: float = 0.
    free_limb: Limb | None = None
    # Local +X components for left/right destination pull axes before normalization.
    hand_target_pull_x: tuple[float, float] = (.25, -.25)
    undercling_target: Limb | None = None


_FAMILIES = {
    "compact_anchor": _Family(((-.06, .04), (.06, .04), (-.13, .06), (.13, .06))),
    "wide": _Family(((-.11, .06), (.12, .06), (-.16, .09), (.16, .09)),
                    ((-.07, .03), (.07, .03), (-.05, 0.), (.05, 0.))),
    "asymmetric_high_step": _Family(((-.08, .08), (.09, .06), (-.13, .19), (.14, .12)),
                                    ((-.04, .14), (.06, .04), (-.035, .17), (.025, .03))),
    "cross_body": _Family(((.33, .13), (.09, .065), (.34, .21), (.14, .08)),
                          ((-.025, .025), (.025, .07), (-.015, .07), (.035, 0.)),
                          hand_target_pull_x=(-.75, -.25)),
    "lateral": _Family(((.18, .015), (.22, .025), (-.14, .025), (.22, .03)),
                       ((.04, .02), (.085, .045), (-.045, .04), (.02, 0.)),
                       free_limb=Limb.LEFT_FOOT, hand_target_pull_x=(-.95, -.95)),
    "slab": _Family(((-.075, .075), (.065, .085), (-.14, .11), (.14, .09)),
                    ((-.02, .025), (.01, .04), (-.015, .025), (.01, .06)), wall_pitch_deg=-9.),
    "overhang": _Family(((-.085, .075), (.10, .065), (-.14, .075), (.15, .11)),
                         ((-.025, .05), (.035, .08), (-.02, .025), (.03, .01)), wall_pitch_deg=12.,
                         undercling_target=Limb.RIGHT_HAND),
}
UNIFIED_LAYOUT_NAMES = tuple(_FAMILIES)

# World-space hinge about which the inclined wall and all its holds rotate.
_PIVOT_Z = .95


def _pitch(vector: Vec3, angle: float) -> Vec3:
    x, y, z = vector
    c, s = math.cos(angle), math.sin(angle)
    return x, c*y - s*z, s*y + c*z


def _pitch_point(point: Vec3, angle: float) -> Vec3:
    x, y, z = _pitch((point[0], point[1], point[2] - _PIVOT_Z), angle)
    return x, y, z + _PIVOT_Z


def _pull(x: float, half_angle: float, upward: bool = False) -> PullCone:
    # An affordance, not a change to the sphere's collision shape.
    axis = (x, -.30, 1. if upward else -1.)
    length = math.hypot(*axis)
    return tuple(v / length for v in axis), half_angle


def make_unified_layout(name: str) -> UnifiedLayout:
    """Return a deterministic geometry-only candidate, without loading a backend."""
    if not isinstance(name, str) or name not in _FAMILIES:
        raise ValueError(f"Unknown unified layout {name!r}; choose from {UNIFIED_LAYOUT_NAMES}")
    family = _FAMILIES[name]
    base = _foundation_scene()
    angle = math.radians(family.wall_pitch_deg)
    walls = tuple(replace(w, center=_pitch_point(w.center, angle), normal=_pitch(w.normal, angle))
                  for w in base.walls) if angle else base.walls
    starts, destinations, pull = {}, {}, {}
    supports, targets = {}, []
    for i, limb in enumerate(Limb):
        source = base.region(base.start_configuration[limb])
        sx, sz = family.supports[i]
        dx, dz = family.destinations[i]
        x, y, z = source.position
        if sx or sz:
            source = replace(source, position=(x + sx, y, z + sz))
        target = replace(source, id=TARGETS[limb.value], position=(x + sx + dx, y, z + sz + dz))
        if angle:
            source, target = (replace(r, position=_pitch_point(r.position, angle), normal=_pitch(r.normal, angle))
                              for r in (source, target))
        supports[source.id] = source
        targets.append(target)
        if limb != family.free_limb:
            starts[limb] = source.id
        destinations[limb] = target.id
        if limb.is_hand:
            pull[source.id] = _pull(0., 55.)
            x_pull = family.hand_target_pull_x[i]
            pull[target.id] = _pull(x_pull, 35. if abs(x_pull) > .5 else 45., limb is family.undercling_target)

    scene = replace(base, walls=walls,
                    contact_regions=tuple(supports[r.id] for r in base.contact_regions) + tuple(targets),
                    start_configuration=starts, goal_regions=tuple(destinations.values()),
                    metadata={"layout_id": name, "qualification": "candidate_only"})
    return UnifiedLayout(name, scene, MappingProxyType(destinations), MappingProxyType(pull))


def build_layout_mjcf(layout: UnifiedLayout, build_scene: Callable[[BoulderScene], str]) -> str:
    """Adapt a Track A-style MJCF builder that only accepts axis-aligned walls.

    Bind the chosen body/profile when supplying ``build_scene``. The wall center
    and hold poses are already in world coordinates; this adds only the wall
    orientation, retaining the builder's colliders and contact pairs.
    No compilation, pose initialization or validation of contact takes place.
    """
    scene = layout.scene
    tilted = tuple(w for w in scene.walls if w.normal != (0., -1., 0.))
    if not tilted:
        return build_scene(scene)
    if any(w.normal[0] != 0. or w.normal[1] >= 0. for w in tilted):
        raise ValueError("Unified layouts support wall pitch about world X only")
    flat = replace(scene, walls=tuple(replace(w, normal=(0., -1., 0.)) for w in scene.walls))
    tree = ET.fromstring(build_scene(flat))
    bodies = {b.get("name"): b for b in tree.findall("./worldbody/body")}
    for wall in tilted:
        half_angle = math.atan2(-wall.normal[2], -wall.normal[1]) / 2.
        bodies[wall.id].set("quat", f"{math.cos(half_angle):.17g} {math.sin(half_angle):.17g} 0 0")
    return ET.tostring(tree, encoding="unicode")
