"""Shared contracts and grip law for the opt-in Native and MJX-Warp owners."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import NamedTuple
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .contact_geometry import canonical_geometry
from .mjcf_builder import END_EFFECTOR_SITES, get_grasp_equality_name
from .schema import Affordance, ClimberProfile, Limb
from .toe_shoe import TOE_SHOE_GEOMS, toe_shoe_xml
from .unified_body import BODY_PROFILES, DIRECTIONAL_CAPTURE_SITES, BodyProfile, Variant, build_unified_mjcf
from .unified_layouts import UnifiedLayout, build_layout_mjcf


class ContactSample(NamedTuple):
    """Limb x hold measurements, optionally with a leading world axis.

    Frame rows are normal (toward limb), tangent1, tangent2. Force is on
    the limb. Points are force-weighted; local positions use anatomical limb
    axes in metres. Slip is the maximum measured contact-point tangential speed.
    Region loads are overlapping toe, heel, medial and lateral bands, in N.
    A zero count means no measured point; zero vectors are not actual frames.
    """

    point_world: object
    normal_world: object
    frame_world: object
    force_world: object
    normal_N: object
    tangent_N: object
    slip_mps: object
    local_pos: object
    count: object
    regions_N: object
    # Toe mesh only: forefoot total, medial intersection, lateral intersection.
    # These are tread-admissible row loads, not guard or legacy policy inputs.
    forefoot_N: object = None


def forefoot_bands(xp, forward, medial):
    """Bin one tread-admissible row in the anatomical box frame (normalized)."""
    toe = forward >= .6
    return xp.stack((toe, toe & (medial >= .55), toe & (medial <= -.55)), axis=-1)


@dataclass(frozen=True)
class GripRules:
    approach_speed_mps: float = .05
    approach_cos: float = math.cos(math.pi / 6)
    max_penetration_m: float = .001
    cone_min_load: float = 30.
    directional_patience_s: float = .020
    cooldown_s: float = .30
    fatigue_rate: float = .01
    recovery_rate: float = .05


@dataclass(frozen=True)
class ContactModel:
    """Compiled model with anatomical frames and physical collider IDs in Limb order."""

    native: mujoco.MjModel
    xml: str
    layout: UnifiedLayout
    variant: Variant
    profile: BodyProfile | ClimberProfile
    rules: GripRules
    hold_ids: tuple[str, ...]
    limb_geoms: np.ndarray
    limb_bodies: np.ndarray
    limb_sites: np.ndarray
    capture_sites: np.ndarray
    hold_geoms: np.ndarray
    hold_sites: np.ndarray
    eq_lookup: np.ndarray
    eq_hands: np.ndarray
    eq_holds: np.ndarray
    eq_bodies: np.ndarray
    stepable: np.ndarray
    foot_normals: np.ndarray
    pull_local: np.ndarray
    cone_cos: np.ndarray
    capacity: np.ndarray
    source: np.ndarray
    destinations: np.ndarray
    shoe: str = "stock"

    @property
    def collision_geoms(self) -> np.ndarray:
        """Physical collider IDs; use ``limb_geoms`` for anatomical frame/size."""
        ids = self.limb_geoms.copy()
        if self.shoe == "toe-v1":
            ids[2:] = [self.native.geom(name).id for name in TOE_SHOE_GEOMS]
        return ids

    @property
    def foot_vertices_normalized(self) -> np.ndarray:
        """Collider vertices [LF/RF, vertex, xyz] in anatomical box half-extents.

        Multiply by ``native.geom_size[limb_geoms[2:]]`` (broadcast over
        vertices) to recover anatomical local metres. Vertex order is not ABI.
        """
        if self.shoe == "stock":
            corners = [(x, y, z) for x in (-1., 1.) for y in (-1., 1.) for z in (-1., 1.)]
            return np.array([corners, corners])

        m = self.native
        vertices = []
        rot = np.empty(9)
        for frame, collider in zip(self.limb_geoms[2:], self.collision_geoms[2:]):
            mesh = m.geom_dataid[collider]
            start, count = m.mesh_vertadr[mesh], m.mesh_vertnum[mesh]
            # MuJoCo recenters/rotates the mesh. Both geoms share a body frame.
            mujoco.mju_quat2Mat(rot, m.geom_quat[collider])
            body = m.mesh_vert[start:start + count] @ rot.reshape(3, 3).T + m.geom_pos[collider]
            mujoco.mju_quat2Mat(rot, m.geom_quat[frame])
            vertices.append(((body - m.geom_pos[frame]) @ rot.reshape(3, 3)) / m.geom_size[frame])
        return np.stack(vertices)

    @property
    def model_sha256(self) -> str:
        return hashlib.sha256(self.xml.encode()).hexdigest()


def build_contact_model(layout, variant=Variant.TRACK_A, profile=None, *, timestep=.002, shoe="stock"):
    """Compile by name; only directional-v1 supports the diagnostic toe-v1 shoe."""
    variant = Variant(variant)
    if not isinstance(shoe, str) or shoe not in ("stock", "toe-v1"):
        raise ValueError("shoe must be 'stock' or 'toe-v1'")
    if shoe == "toe-v1" and variant is not Variant.DIRECTIONAL:
        raise ValueError("toe-v1 requires directional-v1 (C)")
    if timestep not in (.001, .002):
        raise ValueError("unified experiments support 1 ms and 2 ms timesteps")
    if profile is None:
        profile = ClimberProfile("baseline") if variant is Variant.TRACK_A else BODY_PROFILES["baseline"]
    xml = build_layout_mjcf(layout, lambda scene: build_unified_mjcf(scene, variant, profile))
    if variant is Variant.DIRECTIONAL or timestep != .002:
        tree = ET.fromstring(xml)
        tree.find("option").set("timestep", str(timestep))
        if variant is Variant.DIRECTIONAL:
            for link in tree.findall("./equality/connect"):
                hand = link.attrib.pop("site1").removesuffix("_grasp_site").removesuffix("_hand_site")
                hold = link.attrib.pop("site2").removeprefix("site_")
                link.attrib.update(body1=f"{hand}_hand", body2=f"contact_{hold}", anchor="0 0 0")
        xml = ET.tostring(tree, encoding="unicode")
    if shoe == "toe-v1":
        xml = toe_shoe_xml(xml)
    m = mujoco.MjModel.from_xml_string(xml)
    if (m.opt.cone != mujoco.mjtCone.mjCONE_PYRAMIDAL or m.eq_active0.any()
            or not np.all(m.eq_type == mujoco.mjtEq.mjEQ_CONNECT)
            or not np.all(m.actuator_dyntype == mujoco.mjtDyn.mjDYN_NONE)
            or not np.isin(m.geom_condim, (1, 3)).all() or not np.isin(m.pair_dim, (1, 3)).all()):
        raise ValueError("unsupported compiled contact or actuator representation")
    limbs, regions = tuple(Limb), layout.scene.contact_regions
    holds = tuple(r.id for r in regions)
    hold_geoms = np.array([m.geom(f"geom_{h}").id for h in holds])
    eff = np.array([m.geom(f"{limb.value.lower()}_geom").id for limb in limbs])
    sites = np.array([m.site(END_EFFECTOR_SITES[l]).id for l in limbs])
    capture = np.array([m.site(DIRECTIONAL_CAPTURE_SITES[l]).id for l in limbs[:2]]) \
        if variant is Variant.DIRECTIONAL else sites[:2]
    eq = np.full((2, len(holds)), -1)
    hs = np.full((4, len(holds)), -1)
    pull = np.zeros((len(holds), 3))
    cosine = np.full(len(holds), -1.)
    for h, region in enumerate(regions):
        if Affordance.GRASP in region.affordances:
            if variant is Variant.DIRECTIONAL:
                axis, cone = layout.pull_local[region.id]
                norm = np.linalg.norm(axis)
                if not math.isfinite(norm) or norm <= 0. or not 0. < cone <= 180.:
                    raise ValueError(f"invalid pull cone for {region.id}")
                pull[h], cosine[h] = np.asarray(axis) / norm, math.cos(math.radians(cone))
            for i, limb in enumerate(limbs[:2]):
                eq[i, h] = m.equality(get_grasp_equality_name(limb, region.id)).id
                hs[i, h] = m.site(f"site_{region.id}").id
        if Affordance.STEP in region.affordances:
            hs[2:, h] = m.site(f"site_step_{region.id}").id
    hi, ho = np.nonzero(eq >= 0)
    order = np.argsort(eq[hi, ho])
    hi, ho = hi[order], ho[order]
    if not np.array_equal(eq[hi, ho], np.arange(m.neq)) or m.neq == 0:
        raise ValueError("expected only predeclared hand point links")
    eq_bodies = np.stack((m.geom_bodyid[eff[hi]], m.geom_bodyid[hold_geoms[ho]]), axis=-1)
    if variant is Variant.DIRECTIONAL and not np.array_equal(eq_bodies, np.stack((m.eq_obj1id, m.eq_obj2id), -1)):
        raise ValueError("body connects must list the hand first and the hold second")
    rules = GripRules(fatigue_rate=profile.grip_fatigue_rate, recovery_rate=profile.grip_recovery_rate)
    return ContactModel(m, xml, layout, variant, profile, rules, holds, eff, m.geom_bodyid[eff], sites,
                        capture, hold_geoms, hs, eq, hi, ho, eq_bodies, hs[2] >= 0,
                        np.array([canonical_geometry(r).foot_surface_frame.normal for r in regions]),
                        pull, cosine, np.array([r.grip_quality * profile.grip_capacity for r in regions]),
                        np.array([holds.index(layout.scene.start_configuration[l]) if l in layout.scene.start_configuration
                                  else -1 for l in limbs]), np.array([holds.index(layout.destinations[l]) for l in limbs]),
                        shoe=shoe)


def grip_update(xp, rules, dt, stamina, violation_s, cooldown_s, active, base_N,
                equality_N, load_world, pull_world, cone_cos, valid):
    """One applied interval. Both magnitude and equality cap are immediate guards.

    Only directional overload is debounced. The caller combines applied and
    endpoint decisions without advancing clocks or fatigue twice. Net load is
    hand-on-hold, not the connect reaction on the hand.
    """
    mag = xp.linalg.norm(load_world, axis=-1)
    dot = xp.sum(load_world * pull_world, axis=-1)
    demand = xp.maximum(equality_N, mag)
    finite = xp.isfinite(demand) & xp.isfinite(dot) & xp.isfinite(base_N) & (base_N > 0.)
    ratio = xp.where(active & finite, demand / xp.maximum(base_N, 1e-6), 0.)
    spent = xp.maximum(0., stamina - dt * rules.fatigue_rate * xp.square(ratio))
    recovered = stamina - (1. - stamina) * xp.expm1(-dt * rules.recovery_rate)
    next_stamina = xp.where(active, spent, recovered)
    direction = active & (mag > rules.cone_min_load) & (dot < cone_cos * mag) & (cone_cos > -1.)
    clock = xp.where(direction, violation_s + dt, 0.)
    reason = xp.where(~active, 0, xp.where(~valid | ~finite, 2,
                      xp.where(demand > base_N * next_stamina, 3,
                               xp.where(direction & (clock >= rules.directional_patience_s - 1e-8), 4, 0))))
    cooldown = xp.where(reason > 0, rules.cooldown_s, xp.maximum(0., cooldown_s - dt))
    return next_stamina, xp.where(reason > 0, 0., clock), cooldown, reason, dot


def decode_continuous(xp, request):
    """Neutral band keeps the sampled state; nonfinite input is handled by the owner."""
    return xp.where(request < -.5, -1, xp.where(request > .5, 1, 0))
