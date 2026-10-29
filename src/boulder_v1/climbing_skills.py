"""Declared physical climbs on one native episode, independent of Gym horizons.

Construction and reference queries do not integrate. Only the maintained static
and transfer owners step physics or account for fatigue. The extended hold bank
is not the nine-hold observation/action ABI used by existing learned policies.
"""
from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
import hashlib
import math
from numbers import Real
from types import MappingProxyType
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .ascending_sequence import foot_motion
from .contact_geometry import ContactMode, canonical_geometry
from .contact_reference import ContactContinuationSpec
from .execution import ExecutionContext, execution_boundary
from .geometry_preflight import contact_pairs, inspect_path_geometry, inspect_pose_geometry
from .foot_planning import FootPathSpec, assess_foot_path_support, plan_foot_path
from .grasp import GraspManager
from .locomotion import _supported_hold_geometry, get_state_summary
from .mjcf_builder import build_mjcf
from .motion_support import estimate_support_torques
from .reference_candidates import choose_hand_reference
from .rl_fixture import make_rl_fixture
from .schema import Affordance, ClimberProfile, Limb, SourceType
from .static_control import StaticStartupSpec, execute_static_hold
from .static_state import _integration_state, initialize_static_reference
from .support import FORCE_TOLERANCE, MAX_SLIP_SPEED, MIN_FOOT_LOAD, fresh_data
from .support_allocation import support_allocation_scope
from .foot_transfer import FootRequest
from .transfers import TransferRequest, _contact_handoff_error, _request_error, execute_transfer
from .whole_body_motion import plan_timed_preparation, reference_frames


LEVEL_TWO_TARGETS = MappingProxyType({
    Limb.RIGHT_HAND: "reach_target_2", Limb.LEFT_HAND: "left_reach_target_2",
    Limb.LEFT_FOOT: "foot_target_2", Limb.RIGHT_FOOT: "right_foot_target_2",
})


def _model_hash(model):
    buffer = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, buffer=buffer)
    return hashlib.sha256(buffer.tobytes()).hexdigest()


def _planning_config(foot_path, allocation_mode, preparation_s=None, source_startup=None, reference_continuation=None):
    if (foot_path is None and allocation_mode == "legacy" and preparation_s is None
            and source_startup is None and reference_continuation is None):
        return {}
    return {"planning_config": {"foot_path": asdict(foot_path) if foot_path is not None else None,
            "foot_path_role": "session_default", "allocation_mode": allocation_mode, "native_success_certified": False,
            "continuous_certified": False, "actual_shaper_certified": False,
            **({"preparation_s": preparation_s} if preparation_s is not None else {}),
            **({"source_startup": asdict(source_startup)} if source_startup is not None else {}),
            **({"reference_continuation": asdict(reference_continuation)} if reference_continuation is not None else {})}}


def build_skill_fixture(profile=None, timestep=.002, *, levels=2, task=None, layout="legacy"):
    """Return model, untouched data, immutable scene, profile, seed and inputs.

    Level one is the original short fixture. Level two geometry v2 adds exactly
    four holds at a common 0.18 m first-to-second-tier pitch. All coordinates are
    world-fixed, including for profiles with different lengths or grip capacity.
    The constructor task sets hand-column quality; added hands inherit it. Opt-in
    outboard v3 is a NEW task, not a repair of archived v2: only its added feet
    move, from fixed baseline source/first-tier shoe envelope inequalities.
    """
    if isinstance(levels, bool) or not isinstance(levels, int) or levels not in (1, 2):
        raise ValueError("Only levels=1 (short) and levels=2 are supported")
    if isinstance(timestep, bool) or not isinstance(timestep, Real) or timestep not in (.001, .002):
        raise ValueError("Skill fixtures require a 1 ms or 2 ms native timestep")
    if profile is not None and not isinstance(profile, ClimberProfile):
        raise TypeError("profile must be a ClimberProfile")
    if not isinstance(layout, str) or layout not in ("legacy", "outboard") or layout == "outboard" and levels != 2:
        raise ValueError("layout must be 'legacy', or 'outboard' with levels=2")
    _, _, source_scene, profile, seed, baseline_inputs = make_rl_fixture(profile, timestep, task=task)
    baseline = ClimberProfile("geometry_reference")
    hand_pitch, foot_pitch = (.18, .18) if levels == 2 else (.25 * baseline.arm_reach, .1 * baseline.leg_reach)
    additions = []
    geometry_preflight = None
    outboard = None
    if levels == 2:
        # Read shoe dimensions from a baseline-only compilation, never the
        # actor's morphology. This model is geometry evidence, not an episode.
        if layout == "outboard":
            geometry_model, _, design_scene, _, design_seed, _ = make_rl_fixture(baseline, timestep, task=task)
            design_data = mujoco.MjData(geometry_model)
            design_data.qpos[:] = design_seed
            design_data.eq_active[:] = False
            mujoco.mj_kinematics(geometry_model, design_data)
            colliders = []
            paired = set(map(int, np.r_[geometry_model.pair_geom1, geometry_model.pair_geom2]))
            for gid in range(geometry_model.ngeom):
                if (geometry_model.body_weldid[geometry_model.geom_bodyid[gid]] == 0
                        or not (geometry_model.geom_contype[gid] or geometry_model.geom_conaffinity[gid] or gid in paired)):
                    continue
                rotation = design_data.geom_xmat[gid].reshape(3, 3)
                size, kind = geometry_model.geom_size[gid], int(geometry_model.geom_type[gid])
                if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
                    half = np.full(3, size[0])
                elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
                    half = size[0] + np.abs(rotation[:, 2]) * size[1]
                elif kind == mujoco.mjtGeom.mjGEOM_BOX:
                    half = np.abs(rotation) @ size
                elif kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
                    half = np.sqrt((rotation ** 2) @ (size ** 2))
                else:
                    radius = float(geometry_model.geom_rbound[gid])
                    if not math.isfinite(radius) or radius <= 0:
                        raise ValueError("Outboard design requires a finite collider bound")
                    half = np.full(3, radius)
                center = design_data.geom_xpos[gid]
                colliders.append({"geom": geometry_model.geom(gid).name, "geom_type": kind,
                                  "minimum_world_m": tuple(map(float, center - half)),
                                  "maximum_world_m": tuple(map(float, center + half))})
            outboard = {"scope": "Fixed baseline source AABBs and nominal first-tier planted shoe envelopes only; NEW task",
                        "source_only": True, "whole_motion_clearance_certified": False,
                        "native_success_certified": False, "construction_margin_m": .02,
                        "design_profile": baseline.to_dict(), "design_seed_qpos": tuple(map(float, design_seed)),
                        "design_model_binary_sha256": _model_hash(geometry_model),
                        "source_colliders": colliders, "feet": {}}
        else:
            geometry_model = mujoco.MjModel.from_xml_string(build_mjcf(source_scene, baseline))
        pitch_interval = (-.25, 0.)
        geometry_preflight = {"scope": "Analytic full shoe-box pitch sweep and ideal vertical source lift only; not native feasibility",
                               "whole_body_wall_clearance_certified": False,
                               "native_success_certified": False,
                               "unassessed": "Actual native shoe paths and full-body/wall collisions remain unassessed",
                               "pitch_interval_rad": pitch_interval, "feet": {}}
        for limb, first in ((Limb.RIGHT_HAND, "reach_target"), (Limb.LEFT_HAND, "left_reach_target")):
            region = source_scene.region(first)
            additions.append(replace(region, id=LEVEL_TWO_TARGETS[limb],
                                     position=(*region.position[:2], region.position[2] + hand_pitch)))
        # Return to the original columns, above the entire ideal pitched shoe.
        for limb, first in ((Limb.LEFT_FOOT, "foot_target"), (Limb.RIGHT_FOOT, "right_foot_target")):
            region = source_scene.region(source_scene.start_configuration[limb])
            geometry = canonical_geometry(region)
            first_geometry = canonical_geometry(source_scene.region(first))
            position = (*region.position[:2], source_scene.region(first).position[2] + foot_pitch)
            target = replace(region, id=LEVEL_TWO_TARGETS[limb], position=position)
            target_geometry = canonical_geometry(target)
            shoe = geometry_model.geom(f"{limb.value.lower()}_geom")
            site = geometry_model.site(f"{limb.value.lower()}_site")
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, shoe.quat)
            center_from_site = rotation.reshape(3, 3).T @ (shoe.pos - site.pos)
            corners = center_from_site + np.array([(x, y, z) for x in (-1, 1)
                                                   for y in (-1, 1) for z in (-1, 1)]) * shoe.size
            # Each corner's height is y*sin(pitch) + z*cos(pitch). Its maximum
            # occurs at an interval endpoint or atan2(y, z), never between them.
            pitches = np.r_[pitch_interval, np.arctan2(corners[:, 1], corners[:, 2])]
            pitches = pitches[(pitches >= pitch_interval[0]) & (pitches <= pitch_interval[1])]
            roof = float(np.max(np.sin(pitches[:, None]) * corners[:, 1]
                                + np.cos(pitches[:, None]) * corners[:, 2]))
            lift = first_geometry.foot_frame.position[2] - geometry.foot_frame.position[2] + .02
            target_half = np.abs(np.array(target_geometry.body_frame.rotation)) @ target_geometry.size
            if outboard is not None:
                band = (position[2] - target_half[2], position[2] + target_half[2])
                intersecting = [c for c in colliders
                                if c["minimum_world_m"][2] <= band[1] and c["maximum_world_m"][2] >= band[0]]
                body_bound = max((max(abs(c["minimum_world_m"][0]), abs(c["maximum_world_m"][0]))
                                  for c in intersecting), default=0.)
                planted = np.array(first_geometry.foot_frame.position) + corners @ np.array(first_geometry.foot_frame.rotation).T
                shoe_bound = float(np.max(np.abs(planted[:, 0])))
                outboard["feet"][limb.value] = {
                    "upper_ledge_z_band_m": tuple(map(float, band)),
                    "source_band_colliders": tuple(c["geom"] for c in intersecting),
                    "source_body_abs_x_bound_m": body_bound, "first_tier_shoe_abs_x_bound_m": shoe_bound,
                    "first_tier_shoe_minimum_world_m": tuple(map(float, np.min(planted, axis=0))),
                    "first_tier_shoe_maximum_world_m": tuple(map(float, np.max(planted, axis=0))),
                    "ledge_x_half_extent_m": float(target_half[0]),
                    "required_abs_x_m": max(body_bound, shoe_bound) + float(target_half[0]) + .02}
            gap = float(position[2] - target_half[2] - (geometry.foot_frame.position[2] + lift + roof))
            if gap <= 0:
                raise ValueError(f"{target.id}: second-tier ledge overlaps the ideal pitched source-lift envelope")
            wall_gaps = {}
            for wall in source_scene.walls:
                normal = np.array(wall.normal)
                wall_geom = geometry_model.geom(f"{wall.id}_geom")
                wall_center = geometry_model.body(int(wall_geom.bodyid[0])).pos + wall_geom.pos
                target_extent = np.abs(normal @ np.array(target_geometry.body_frame.rotation)) @ target_geometry.size
                wall_gap = float((position - wall_center) @ normal - np.abs(normal) @ wall_geom.size - target_extent)
                if wall_gap <= 0:
                    raise ValueError(f"{target.id}: second-tier ledge crosses the compiled wall's outward face")
                wall_gaps[wall.id] = wall_gap
            geometry_preflight["feet"][limb.value] = {
                "shoe_half_extents_m": tuple(float(v) for v in shoe.size),
                "shoe_collider_center_local_m": tuple(float(v) for v in shoe.pos),
                "shoe_site_local_m": tuple(float(v) for v in site.pos),
                "shoe_roof_above_site_m": roof, "source_to_first_tier_lift_m": lift,
                "ideal_source_lift_vertical_gap_m": gap, "wall_face_gaps_m": wall_gaps}
            additions.append(target)
        if outboard is not None:
            common_x = max(f["required_abs_x_m"] for f in outboard["feet"].values())
            outboard["common_abs_x_m"] = common_x
            feet = {LEVEL_TWO_TARGETS[l] for l in (Limb.LEFT_FOOT, Limb.RIGHT_FOOT)}
            additions = [replace(r, position=(math.copysign(common_x, r.position[0]), *r.position[1:]))
                         if r.id in feet else r for r in additions]
    scene = replace(source_scene, contact_regions=(*source_scene.contact_regions, *additions),
                    goal_regions=tuple(LEVEL_TWO_TARGETS.values()) if levels == 2 else source_scene.goal_regions)
    tree = ET.fromstring(build_mjcf(scene, profile))
    tree.find("option").attrib.update(timestep=str(timestep), iterations="100", tolerance="1e-10")
    xml = ET.tostring(tree, encoding="unicode")
    # Preserve the exact construction inputs before allocating the live data.
    inputs = {"fixture": "climbing_skill_two_level" if levels == 2 else "climbing_skill_short",
              "levels": levels, "geometry_version": 2 if levels == 2 else 1,
              "profile": profile.to_dict(), "scene": scene.to_dict(),
              "task": dict(baseline_inputs["task"]),
              "seed_qpos": tuple(float(v) for v in seed), "dt_s": float(timestep),
              "mjcf_xml": xml, "model_xml_sha256": hashlib.sha256(xml.encode()).hexdigest(),
              "baseline_model_xml_sha256": baseline_inputs["model_xml_sha256"],
              "hand_pitch_m": hand_pitch, "foot_pitch_m": foot_pitch,
              "foot_tier_geometry_preflight": geometry_preflight,
              "level_two_targets": {l.value: h for l, h in LEVEL_TWO_TARGETS.items()} if levels == 2 else {},
              "contact_geometry": {r.id: canonical_geometry(r) for r in scene.contact_regions}}
    model = mujoco.MjModel.from_xml_string(xml)
    if outboard is not None:
        inputs.update(fixture="climbing_skill_outboard_two_level", layout="outboard", geometry_version=3,
                      outboard_geometry_design=outboard)
        report = inspect_pose_geometry(model, seed, contact_pairs(model, scene.start_configuration))
        inputs["source_geometry_preflight"] = report.to_dict()
        if not report.feasible:
            raise ValueError("GEOMETRY_PREFLIGHT_FAILED: outboard actor source: " + str(report.to_dict()))
        checks = []
        for scale in (.95, 1., 1.05):
            design_profile = replace(baseline, name=f"geometry_reference_lengths_{scale}",
                upper_arm_length=baseline.upper_arm_length * scale, forearm_length=baseline.forearm_length * scale,
                thigh_length=baseline.thigh_length * scale, shin_length=baseline.shin_length * scale)
            if scale == 1.:
                checked_seed = design_seed
            else:
                _, _, checked_scene, _, checked_seed, _ = make_rl_fixture(design_profile, timestep, task=task)
                if checked_scene != design_scene:
                    raise ValueError("Outboard validation cannot move the fixed source world")
            checked_model = mujoco.MjModel.from_xml_string(build_mjcf(scene, design_profile))
            checked = inspect_pose_geometry(checked_model, checked_seed,
                                            contact_pairs(checked_model, scene.start_configuration))
            checks.append({"length_scale": scale, "profile": design_profile.to_dict(), "geometry": checked.to_dict()})
            if not checked.feasible:
                raise ValueError("GEOMETRY_PREFLIGHT_FAILED: outboard declared source domain: " + str(checks[-1]))
        outboard["declared_source_checks"] = checks
    inputs["model_binary_sha256"] = _model_hash(model)
    data = mujoco.MjData(model)
    registration = GraspManager(model, data, scene, profile=profile)
    for region in scene.contact_regions:
        if region.source_type == SourceType.HOLD and Affordance.GRASP in region.affordances:
            for limb in (Limb.LEFT_HAND, Limb.RIGHT_HAND):
                registration.registered_attachment(limb, region)
    return model, data, scene, profile, seed, inputs


@dataclass(frozen=True)
class SequenceSpec:
    """Preregistered moves and physical endpoint requirements, not a policy."""

    name: str
    moves: tuple[tuple[Limb, str], ...]
    goal_contacts: Mapping[Limb, str]
    min_pelvis_rise_m: float | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Sequence name must be nonempty")
        moves = tuple(tuple(move) for move in self.moves)
        if not moves or any(len(m) != 2 or not isinstance(m[0], Limb)
                            or not isinstance(m[1], str) or not m[1].strip() for m in moves):
            raise ValueError("Moves require nonempty (Limb, target HOLD id) pairs")
        if (not isinstance(self.goal_contacts, Mapping) or not self.goal_contacts
                or any(not isinstance(l, Limb) or not isinstance(h, str) or not h.strip()
                       for l, h in self.goal_contacts.items())):
            raise ValueError("goal_contacts requires a nonempty subset of actual Limb keys and HOLD ids")
        rise = self.min_pelvis_rise_m
        if rise is not None and (isinstance(rise, bool) or not isinstance(rise, Real)
                                 or not math.isfinite(rise) or rise < 0):
            raise ValueError("min_pelvis_rise_m must be finite and nonnegative or None")
        object.__setattr__(self, "moves", moves)
        object.__setattr__(self, "goal_contacts", MappingProxyType(dict(self.goal_contacts)))

    def validate(self, scene):
        for limb, hold in (*self.moves, *self.goal_contacts.items()):
            region = scene.region(hold)
            affordance = Affordance.GRASP if limb.is_hand else Affordance.STEP
            if region.source_type != SourceType.HOLD or affordance not in region.affordances:
                raise ValueError(f"{limb.value}: {hold} is not an eligible HOLD")


def _valid_contacts(snapshot):
    if snapshot.mode != ContactMode.PHYSICAL or set(snapshot.configuration) != set(Limb):
        return False
    for limb in (Limb.LEFT_HAND, Limb.RIGHT_HAND):
        hand = snapshot.hands[limb]
        if (not hand.active or not hand.valid or not hand.measurement_valid or hand.capacity is None
                or not np.isfinite([hand.load, hand.capacity, *hand.force_world]).all()
                or hand.load > hand.capacity or hand.region_id != snapshot.configuration[limb]):
            return False
    for limb in (Limb.LEFT_FOOT, Limb.RIGHT_FOOT):
        foot = snapshot.feet[limb]
        if (not foot.measurement_valid or not foot.supporting or foot.slipping
                or not np.isfinite([foot.normal_force, foot.tangential_speed]).all()
                or foot.normal_force <= MIN_FOOT_LOAD or foot.tangential_speed > MAX_SLIP_SPEED
                or any(c.normal_force > FORCE_TOLERANCE and not c.admissible for c in foot.contacts)
                or not _supported_hold_geometry(foot, snapshot.configuration[limb])):
            return False
    return True


from .whole_body_control import DynamicsSpec, dynamics_boundary


class NativeClimbingSession:
    """One-shot native owner facade suitable for external QualityMeter taps.

    ``__init__`` builds only. Attach instrumentation before ``initialize()`` to
    include the 2 s source hold. Wrap each ``move`` separately with its moving
    limb metadata when collecting action quality. There is no reset or Gym done.
    ``last_transfer`` is the raw native mapping with continuation audit fields;
    ``last_selection`` is the hand/bounded-foot selection object, or None.
    preparation_s=None retains hand 2 s / foot 4 s guides. Measured-root/coordinated/contact paths
    opt into timed preparation; explicit foot requests own their effective path.
    Opt-in foot_path also requires selected nominal preparation evidence; stock
    feet without a bounded assessment reject locally instead of inventing poses.
    reference_continuation requires coordinated/contact tracking; an explicit foot request
    owns its continuation as well as its path, without inheriting session defaults.
    """

    def __init__(self, profile=None, timestep=.002, *, fixture="two_level", foot_reference_mode="stock",
                 execution_mode="training", keep_samples=False, task=None, allocation_mode="legacy",
                 foot_path: FootPathSpec | None = None, preparation_s=None,
                 source_startup: StaticStartupSpec | None = None,
                 reference_continuation: ContactContinuationSpec | None = None, dynamics: DynamicsSpec | None = None):
        if fixture not in ("short", "two_level", "outboard_two_level"):
            raise ValueError("fixture must be 'short', 'two_level' or 'outboard_two_level'")
        layout = {"layout": "outboard"} if fixture == "outboard_two_level" else {}
        self._bind(*build_skill_fixture(profile, timestep, levels=1 if fixture == "short" else 2, task=task, **layout),
                   foot_reference_mode=foot_reference_mode, execution_mode=execution_mode, keep_samples=keep_samples,
                   allocation_mode=allocation_mode, **({"foot_path": foot_path} if foot_path is not None else {}),
                   **({"preparation_s": preparation_s} if preparation_s is not None else {}),
                   **({"source_startup": source_startup} if source_startup is not None else {}),
                    **({"reference_continuation": reference_continuation} if reference_continuation is not None else {}),
                    **({"dynamics": dynamics} if dynamics is not None else {}))

    def _bind(self, model, data, scene, profile, seed, inputs, *, foot_reference_mode, execution_mode, keep_samples,
              allocation_mode="legacy", foot_path: FootPathSpec | None = None, preparation_s=None,
              source_startup: StaticStartupSpec | None = None,
               reference_continuation: ContactContinuationSpec | None = None, dynamics: DynamicsSpec | None = None):
        ExecutionContext(execution_mode)
        with support_allocation_scope(allocation_mode):
            pass  # Validate without changing the enclosing allocation policy.
        if foot_reference_mode not in ("stock", "bounded"):
            raise ValueError("foot_reference_mode must be 'stock' or 'bounded'")
        if not isinstance(keep_samples, bool):
            raise TypeError("keep_samples must be a bool")
        if preparation_s is not None:
            dt = float(model.opt.timestep)
            if (isinstance(preparation_s, bool) or not isinstance(preparation_s, Real)
                    or not math.isfinite(preparation_s) or preparation_s <= 0
                    or not math.isfinite(dt) or dt <= 0
                    or not math.isfinite(ticks := preparation_s / dt) or round(ticks) < 1
                    or abs(ticks - round(ticks)) > 1e-8):
                raise ValueError("preparation_s requires positive finite integral native intervals")
            preparation_s = float(preparation_s)
        if foot_path is not None:
            if not isinstance(foot_path, FootPathSpec):
                raise ValueError("foot_path must be an immutable FootPathSpec or None")
            foot_path.validate(float(model.opt.timestep))
        if reference_continuation is not None:
            if not isinstance(reference_continuation, ContactContinuationSpec):
                raise ValueError("reference_continuation must be an immutable ContactContinuationSpec or None")
            reference_continuation.validate(float(model.opt.timestep))
            if foot_path is not None and foot_path.tracking_mode not in ("coordinated", "contact"):
                raise ValueError("reference_continuation requires a coordinated/contact foot_path when a session path is supplied")
        if getattr(foot_path, "tracking_mode", None) == "contact" and reference_continuation is None:
            raise ValueError("Contact mode requires explicit alignment and capture deadlines")
        if dynamics is not None and (not isinstance(dynamics, DynamicsSpec)
                or getattr(foot_path, "tracking_mode", None) != "contact" or reference_continuation is None):
            raise ValueError("Dynamics control requires DynamicsSpec and persistent contact world-task planning")
        if source_startup is not None:
            if not isinstance(source_startup, StaticStartupSpec):
                raise ValueError("source_startup must be an immutable StaticStartupSpec or None")
            dt = float(model.opt.timestep)
            ticks = source_startup.transition_s / dt if math.isfinite(dt) and dt > 0 else math.nan
            if not math.isfinite(ticks) or ticks < 1 or abs(ticks - round(ticks)) > 1e-8:
                raise ValueError("source_startup transition_s requires positive integral native intervals")
        self.model, self.data, self.scene, self.profile = model, data, scene, profile
        self.seed, self.fixture_inputs = seed, inputs
        self.foot_reference_mode, self.execution_mode, self.keep_samples = foot_reference_mode, execution_mode, keep_samples
        self.allocation_mode = allocation_mode
        self.foot_path = foot_path
        self.preparation_s = preparation_s
        self.source_startup = source_startup
        self.reference_continuation = reference_continuation
        self.dynamics = dynamics
        self._bound_dynamics = dynamics
        self.reference = self.manager = None
        self.reference_state = None
        self.last_transfer = self.last_selection = self.initial_static = None
        self.source_geometry_preflight = None
        self.initialized = self._initialization_attempted = self._stopped = False

    @property
    def unwrapped(self):
        return self

    def preflight_source(self):
        """Read-only full seed inspection; no admission, capture, reset or integration."""
        return inspect_pose_geometry(self.model, self.seed, contact_pairs(self.model, self.scene.start_configuration))

    @execution_boundary
    @dynamics_boundary
    def initialize(self, *, observer=None):
        if self._initialization_attempted:
            raise RuntimeError("A climbing session can initialize only once; construct a fresh session")
        self._initialization_attempted = True
        self._stopped = True
        try:
            self.source_geometry_preflight = self.preflight_source()
            if not self.source_geometry_preflight.feasible:
                raise ValueError(str(self.source_geometry_preflight.to_dict()))
        except ValueError as error:
            reason = "GEOMETRY_PREFLIGHT_FAILED: " + str(error)
            self.initial_static = {"success": False, "status": "GEOMETRY_PREFLIGHT_FAILED", "reason": reason,
                                   "steps": 0, "duration_s": 0., "geometry_preflight":
                                   self.source_geometry_preflight.to_dict() if self.source_geometry_preflight else None,
                                   **_planning_config(self.foot_path, self.allocation_mode, self.preparation_s,
                                                      self.source_startup, self.reference_continuation)}
            raise ValueError(reason) from error
        with support_allocation_scope(self.allocation_mode):
            self.reference, self.manager = initialize_static_reference(
                self.model, self.data, self.scene, self.profile, self.seed, self.scene.start_configuration)
            self.manager.enable_fatigue()
            self.initialized = True
            self.initial_static = execute_static_hold(
                self.model, self.data, self.scene, self.profile, self.reference, self.manager,
                duration=2., settle=1., score_window=.5, keep_samples=False, observer=observer,
                **({"startup": self.source_startup} if self.source_startup is not None else {}),
                **({"interval_clearance": True} if self.reference_continuation is not None else {}))
        self.initial_static.update(_planning_config(self.foot_path, self.allocation_mode, self.preparation_s,
                                                    self.source_startup, self.reference_continuation))
        if self.dynamics is not None:
            self.initial_static.setdefault("planning_config", {})["dynamics"] = asdict(self.dynamics)
        self._stopped = not self.initial_static["success"]
        if not self._stopped and getattr(self.foot_path, "tracking_mode", None) == "contact":
            from .contact_motion import initialize_contact_reference
            self._stopped = True
            self.reference_state = initialize_contact_reference(self.model, self.data.qpos,
                self.reference.qpos, np.zeros(self.model.nv), self.manager.contact_configuration(),
                time_s=float(self.data.time))
            if self.dynamics is not None:
                self.reference_state = replace(self.reference_state,
                    motor_torque_Nm=tuple(self.data.ctrl * self.model.actuator_gear[:, 0]),
                    anchor_root_qpos=tuple(self.reference.qpos[:7]))
            self._stopped = False
        return self.initial_static

    def measure(self):
        """Read a fresh endpoint solve without adopting it or advancing a clock."""
        if not self.initialized:
            raise RuntimeError("Initialize the source before measuring a climbing endpoint")
        self.manager.require_session(self.model, self.data, self.scene)
        pelvis = com = measurement_error = None
        try:
            scratch = fresh_data(self.model, self.data)
            pelvis = tuple(float(v) for v in scratch.body("pelvis").xpos)
            com = tuple(float(v) for v in scratch.subtree_com[self.model.body("climber_root").id])
        except ValueError as error:
            measurement_error = str(error)
        snapshot = self.manager.contact_snapshot()
        return {"time_s": float(self.data.time), "pelvis_world_m": pelvis, "climber_com_world_m": com,
                "measurement_error": measurement_error,
                "contacts": dict(snapshot.configuration), "contacts_valid": measurement_error is None and _valid_contacts(snapshot),
                "contact_snapshot": snapshot, "state": get_state_summary(self.model, self.data, self.manager),
                "integration_state": tuple(float(v) for v in _integration_state(self.model, self.data))}

    def _query_state(self):
        gm = self.manager
        return (_integration_state(self.model, self.data).tobytes(),
                get_state_summary(self.model, self.data, gm), id(self.reference), repr(self.reference),
                _model_hash(self.model), id(gm._attachments), tuple((l, id(a), a) for l, a in gm._attachments.items()),
                copy.deepcopy((gm.capture_events, gm.releases, gm.last_capture_failure)),
                tuple(gm.fatigue_snapshot().items()), gm.fatigue_enabled, gm._fatigue_step_count,
                gm._fatigue_last_time, gm.initialized,
                (id(gm.model), id(gm.data), id(gm.scene), id(gm.profile)),
                tuple(getattr(gm, name, None) for name in ("_fatigue_timestep", "_fatigue_warnings", "_fatigue_requested")),
                self.allocation_mode, id(self.foot_path), repr(self.foot_path), self.preparation_s,
                 id(self.source_startup), repr(self.source_startup),
                 id(self.dynamics), repr(self.dynamics),
                *((id(self.reference_continuation), repr(self.reference_continuation))
                  if self.reference_continuation is not None else ()),
                tuple(getattr(self.data, name).tobytes() for name in
                      ("qacc", "qfrc_actuator", "qfrc_constraint", "efc_force", "qfrc_applied", "xfrc_applied")),
                repr(getattr(gm, "_constraints", None)), gm.mode, id(gm), id(getattr(gm, "_constraints", None)),
                tuple((int(w.number), int(w.lastinfo)) for w in self.data.warning),
                *((id(self.reference_state), repr(self.reference_state)) if self.reference_state is not None else ()))

    def _admit_functional_candidate(self, request, path, assessment):
        """Nominal prepared-end admission only; no measured future source is invented."""
        metadata = {"nominal_only": True, "native_execution": False, "continuous_certified": False,
                    "future_fatigue_verified": False, "dynamic_feedback_verified": False,
                    "preparation": None, "preparation_geometry": None, "flight": None, "support": None,
                    "scope": "local timed preparation and prepared-end flight with frozen current support; "
                             "not actual motion or a future native source"}
        if request.foot_request is not None and request.foot_request.reference_continuation is not None:
            metadata["reference_continuation"] = asdict(request.foot_request.reference_continuation)
        stage = "PREPARATION_REFERENCE_INFEASIBLE"
        try:
            duration = self.preparation_s if self.preparation_s is not None else assessment.motion.prepare_s
            contact = path.tracking_mode == "contact"
            timed = plan_timed_preparation(self.model, assessment.preparation_qpos, duration,
                float(self.model.opt.timestep),
                initial_qref=self.reference_state.q_ref if contact else self.reference.qpos,
                initial_qdref=self.reference_state.qd_ref if contact else np.zeros(self.model.nv),
                **({"history_join": True} if contact else {}))
            metadata["preparation"] = {"feasible": timed.feasible, "classification": timed.classification,
                "reason": timed.reason, "failure": timed.failure, "metadata": timed.metadata}
            if not timed.feasible:
                raise ValueError(timed.reason)
            stage = "GEOMETRY_PREFLIGHT_FAILED"
            geometric_path = assessment.preparation_qpos if self.dynamics is not None else timed.qpos
            geometry = inspect_path_geometry(self.model, geometric_path,
                contact_pairs(self.model, request.source_contacts), max_samples=2 * len(geometric_path) - 1)
            metadata["preparation_geometry"] = {k: v for k, v in geometry.to_dict().items() if k != "sample_parameters"}
            if not geometry.feasible:
                raise ValueError("Timed preparation geometry: " + geometry.reason)
            stage = "PATH_PLAN_INFEASIBLE"
            prepared = assessment.preparation_qpos[-1] if self.dynamics is not None else timed.qpos[-1]
            _, frames = reference_frames(self.model, prepared)
            supports = {l: h for l, h in request.source_contacts.items() if l != request.limb}
            plan = plan_foot_path(self.model, prepared, request.limb, frames[request.limb],
                canonical_geometry(self.scene.region(request.target)).foot_frame, path,
                dt=float(self.model.opt.timestep), initial_velocity=timed.qd_ref[-1], measured_qpos=prepared,
                allowed_pairs=contact_pairs(self.model, supports),
                source_pair=contact_pairs(self.model, {request.limb: request.source})[0],
                target_pair=contact_pairs(self.model, {request.limb: request.target})[0])
            metadata["flight"] = {"feasible": plan.feasible, "classification": plan.classification,
                "reason": plan.reason, "metadata": {k: v for k, v in plan.metadata.items() if k != "geometry"}}
            if plan.metadata.get("geometry") is not None:
                metadata["flight"]["geometry"] = {k: v for k, v in plan.metadata["geometry"].items()
                                                    if k != "sample_parameters"}
            if not plan.feasible:
                raise ValueError(plan.reason)
            stage = "SUPPORT_PATH_UNRESOLVED"
            snapshot = self.manager.contact_snapshot()
            points = {}
            for limb, hold in supports.items():
                if not limb.is_foot:
                    continue
                foot = snapshot.feet[limb]
                own = [c.point for c in foot.contacts if c.admissible and c.surface_geom == "geom_" + hold]
                if not own or not foot.measurement_valid or not foot.supporting or foot.slipping:
                    raise ValueError("Require observed own stance-foot support points")
                points[limb] = np.mean(own, axis=0).copy()
            capacities = copy.deepcopy(self.manager._capacity_kwargs(supports))

            def check(pose):
                return estimate_support_torques(self.model, self.scene, self.profile, pose, supports,
                                               foot_points=points, **capacities)

            support = assess_foot_path_support(plan, check, max_samples="all" if path.support_coverage == "all" else 64)
            metadata["support"] = {k: v for k, v in support.items() if k != "selected_indices"}
            if (not support["feasible"] or path.support_coverage == "all"
                    and support["samples_checked"] != support["total_poses"]):
                raise ValueError(support["reason"])
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            return {"feasible": False, "classification": stage, "reason": str(error), "metadata": metadata}
        return {"feasible": True, "classification": "NOMINAL_PREPARED_PATH_FEASIBLE",
                "reason": "Nominal timed preparation and prepared-end flight admitted; native execution unverified",
                "metadata": metadata}

    def _preflight_selected_geometry(self, request, *, effective_path=None):
        """Inspect supplied nominal evidence only; no new IK, adoption or success inference."""
        evidence = {"feasible": False, "classification": "GEOMETRY_PREFLIGHT_UNRESOLVED",
                    "reason": "Selected local reference has not been inspected", "selected_candidate": None,
                    "preparation": None, "hand_reach": None, "continuous_certified": False,
                    "actual_shaper_certified": False, "native_success_certified": False,
                    "scope": "selected sampled nominal candidate only; not global infeasibility or actual motion"}
        try:
            selection = self.last_selection
            if selection is None or not selection.feasible:
                raise ValueError("Require selected bounded assessment evidence, including for planned feet")
            selected = [a for name, a in selection.assessments if name == selection.selected_name and a.feasible]
            if len(selected) != 1:
                raise ValueError("Require exactly one selected feasible assessment")
            assessment = selected[0]
            evidence["selected_candidate"] = selection.selected_name
            preparation = tuple(assessment.preparation_qpos)
            if not preparation:
                raise ValueError("Selected assessment has no preparation_qpos")
            paths = [("preparation", preparation, None)]
            source_pairs = contact_pairs(self.model, request.source_contacts)
            if request.limb.is_hand:
                rows = assessment.diagnostics["reach_results"]
                if not rows:
                    raise ValueError("Selected hand assessment has no reach_results")
                reach = []
                for row in rows:
                    result = row["result"]
                    reach.append(result["qpos"] if isinstance(result, Mapping) else result.qpos)
                supports = {l: h for l, h in request.source_contacts.items() if l != request.limb}
                target_pairs = contact_pairs(self.model, {**supports, request.limb: request.target})
                source_touch = contact_pairs(self.model, {request.limb: request.source})
                # Join the actual supplied preparation endpoint to the first reach
                # pose. Only that boundary/first pose retain source permission.
                policies = (target_pairs + source_touch,) * 2 + (target_pairs,) * (len(reach) - 1)
                paths.append(("hand_reach", (preparation[-1], *reach), policies))
            timed = effective_path is not None and effective_path.tracking_mode in ("measured_root", "coordinated", "contact")
            if timed:
                contact = effective_path.tracking_mode == "contact"
                plan = plan_timed_preparation(self.model, preparation, selection.motion.prepare_s,
                    float(self.model.opt.timestep),
                    initial_qref=self.reference_state.q_ref if contact else self.reference.qpos,
                    initial_qdref=self.reference_state.qd_ref if contact else np.zeros(self.model.nv),
                    **({"history_join": True} if contact else {}))
                evidence["timed_preparation"] = {"feasible": plan.feasible, "classification": plan.classification,
                    "reason": plan.reason, "failure": plan.failure, "metadata": plan.metadata}
                if not plan.feasible:
                    evidence.update(classification=plan.classification, reason=plan.reason)
                    return evidence
                paths[0] = ("preparation", preparation if self.dynamics is not None else plan.qpos, None)
            for phase, poses, policies in paths:
                report = inspect_path_geometry(self.model, poses, source_pairs if policies is None else (),
                                               **({"policies": policies} if policies is not None else {}),
                                               **({"max_samples": 2 * len(poses) - 1} if timed and phase == "preparation" else {}))
                evidence[phase] = report.to_dict()
                if not report.feasible:
                    evidence.update(classification="GEOMETRY_PREFLIGHT_UNRESOLVED" if report.classification == "UNCERTIFIED"
                                    else "GEOMETRY_PREFLIGHT_FAILED", reason=f"Selected nominal {phase}: {report.reason}")
                    return evidence
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            evidence["reason"] = "Selected nominal geometry is unresolved: " + str(error)
            return evidence
        evidence.update(feasible=True, classification="SAMPLED_CLEAR",
                        reason="Selected nominal samples pass; actual shaper, continuous clearance and native success UNVERIFIED")
        return evidence

    @execution_boundary
    @dynamics_boundary
    def move(self, limb, target, *, observer=None, foot_request=None, preparation_mode="auto"):
        """Continue the owned source; none omits a guide, never primitive admission."""
        if not self.initialized or self._stopped:
            raise RuntimeError("A move requires an initialized, nonfailed climbing session")
        if not isinstance(limb, Limb):
            raise TypeError("limb must be a Limb")
        if not isinstance(preparation_mode, str) or preparation_mode not in ("auto", "bounded", "none"):
            raise ValueError("preparation_mode must be auto, bounded or none")
        if preparation_mode == "bounded" and self.foot_reference_mode != "bounded":
            raise ValueError("Bounded preparation requires foot_reference_mode='bounded'")
        stationary_contact_hand = (limb.is_hand and getattr(self.foot_path, "tracking_mode", None) == "contact"
                                   and self.reference_state is not None)
        if preparation_mode == "none" and not stationary_contact_hand and (not limb.is_foot or foot_request is None):
            raise ValueError("No preparation requires an explicit matching foot FootRequest")
        model, data, scene, profile, manager = self.model, self.data, self.scene, self.profile, self.manager
        manager.require_session(model, data, scene)
        before = get_state_summary(model, data, manager)
        integration = tuple(float(v) for v in _integration_state(model, data))
        incoming = self.reference
        previous = self.last_transfer
        if previous is not None and (previous["final_state"] != before
                or previous["final_integration_state"] != integration or incoming is not previous["final_reference"]
                or self.reference_state is not None and previous.get("final_reference_state") is not self.reference_state):
            self._stopped = True
            raise RuntimeError("Climbing boundary changed the exact previous native state/reference")
        contacts = dict(before.contact_configuration)
        explicit_foot = foot_request is not None
        if explicit_foot and (not isinstance(foot_request, FootRequest) or not limb.is_foot
                or (foot_request.limb, foot_request.source, foot_request.target) != (limb, contacts.get(limb), target)
                or manager.mode != ContactMode.PHYSICAL or self.model.numeric("contact_mode").data[0] != 0):
            raise ValueError("Explicit FootRequest requires matching limb/source/target and physical contact mode")
        if not explicit_foot and limb.is_foot and limb in contacts and isinstance(target, str):
            try:
                start = canonical_geometry(scene.region(contacts[limb])).foot_frame
                goal = canonical_geometry(scene.region(target)).foot_frame
                foot_request = FootRequest(limb, contacts[limb], target,
                    lift_m=max(0., goal.position[2] - start.position[2]) + .02, airborne_pitch_rad=-.25)
                if self.foot_reference_mode == "bounded":
                    foot_request = replace(foot_request, lift_s=3., separation_m=.01, separation_s=.3)
                if self.foot_path is not None:
                    foot_request = replace(foot_request, path=self.foot_path)
                if self.reference_continuation is not None:
                    foot_request = replace(foot_request, reference_continuation=self.reference_continuation)
            except KeyError:
                pass  # The stock executor owns atomic invalid-request evidence.
        request = TransferRequest(limb, contacts.get(limb, ""), target, contacts,
                                  support_contacts={l: h for l, h in contacts.items() if l != limb},
                                  hand_reach_s=3., foot_request=foot_request)
        if explicit_foot and (error := _request_error(scene, request, float(model.opt.timestep))) is not None:
            raise ValueError("Invalid explicit FootRequest: " + error[1])
        effective_path = (foot_request.path if foot_request is not None else None) if limb.is_foot else self.foot_path
        contact_tracking = getattr(effective_path, "tracking_mode", None) == "contact"
        if (contact_tracking and self.reference_state is None
                or self.reference_state is not None and not contact_tracking):
            raise ValueError("Persistent contact history must start at the explicit session source and continue on every move")
        timed = effective_path is not None and effective_path.tracking_mode in ("measured_root", "coordinated", "contact")
        prepare_s = self.preparation_s if self.preparation_s is not None else (2. if limb.is_hand else 4.)
        self.last_selection = None
        query_before = self._query_state()
        motion = None
        geometry_check = None
        try:
            with support_allocation_scope(self.allocation_mode):
                if _request_error(scene, request, float(model.opt.timestep)) is None:
                    if preparation_mode == "none":
                        source = inspect_pose_geometry(model, data.qpos, contact_pairs(model, contacts))
                        geometry_check = {"feasible": source.feasible,
                            "classification": "NO_PREPARATION_REQUIRED" if source.feasible else "GEOMETRY_PREFLIGHT_FAILED",
                             "reason": "Explicit contact primitive owns full reference admission; no preparation guide requested"
                                      if source.feasible else source.reason,
                            "source": source.to_dict(), "preparation": {"classification": "NO_PREPARATION_REQUIRED",
                            "samples_checked": 0, "coverage": "not_applicable"}, "hand_reach": None,
                            "continuous_certified": False, "native_success_certified": False}
                    elif limb.is_hand:
                        self.last_selection = choose_hand_reference(
                            model, data, scene, profile, incoming, manager, request, prepare_s=prepare_s)
                    elif self.foot_reference_mode == "bounded":
                        from .foot_reference_candidates import choose_foot_reference
                        self.last_selection = choose_foot_reference(
                            model, data, scene, profile, incoming, manager, request, prepare_s=prepare_s,
                            **({"candidate_admission": lambda assessment: self._admit_functional_candidate(
                                request, effective_path, assessment)} if timed else {}))
                    else:
                        motion = foot_motion(model, data, scene, profile, request, prepare_s)
                    if self.last_selection is not None:
                        motion = self.last_selection.motion
                    if timed and motion is not None:
                        motion = replace(motion, prepare_s=prepare_s, reference_mode="timed")
                        if self.last_selection is not None:
                            self.last_selection = replace(self.last_selection, motion=motion)
                    if (preparation_mode != "none" and effective_path is not None
                            and (self.last_selection is None or self.last_selection.feasible)):
                        # Functional feet were admitted before selection; legacy planned
                        # paths and hands still need the selected-geometry check here.
                        if timed and limb.is_foot and self.last_selection is not None:
                            admitted = [a.diagnostics.get("candidate_admission")
                                        for name, a in self.last_selection.assessments
                                        if name == self.last_selection.selected_name and a.feasible]
                            geometry_check = (dict(admitted[0]) if len(admitted) == 1 and admitted[0] is not None
                                              and admitted[0]["feasible"] is True else
                                              {"feasible": False, "classification": "PATH_PLAN_INFEASIBLE",
                                               "reason": "Selected functional foot lacks prepared-end admission"})
                        else:
                            geometry_check = self._preflight_selected_geometry(request, effective_path=effective_path)
        except Exception:
            self._stopped = True
            raise
        finally:
            query_after = self._query_state()
            if query_before != query_after:
                self._stopped = True
                raise RuntimeError("Reference query mutated live state, reference, fatigue, registry or model")
        audit = {"unchanged": True, "model_sha256_before": query_before[4], "model_sha256_after": query_after[4]}
        if (geometry_check is not None and not geometry_check["feasible"]
                or self.last_selection is not None and not self.last_selection.feasible):
            failure = geometry_check if geometry_check is not None and not geometry_check["feasible"] else {
                "classification": self.last_selection.classification, "reason": self.last_selection.reason}
            move = {"success": False, "status": failure["classification"], "reason": failure["reason"],
                    "steps": 0, "duration_s": 0., "request": request,
                    "initial_state": before, "final_state": before,
                    "initial_integration_state": integration, "final_integration_state": integration,
                    "final_contacts": contacts, "final_reference": None,
                    "readiness": {"ready": False, "duration": 0., "reason": failure["reason"]}}
            if contact_tracking:
                move["final_reference_state"] = self.reference_state
        else:
            try:
                options = {}
                if contact_tracking:
                    from .contact_motion import begin_contact_move
                    options.update(reference_state=begin_contact_move(model, self.reference_state,
                        data.qpos, incoming, contacts, time_s=float(data.time)), contact_path=effective_path,
                        reference_continuation=(foot_request.reference_continuation if foot_request is not None else
                                                self.reference_continuation))
                with support_allocation_scope(self.allocation_mode):
                    move = execute_transfer(model, data, scene, profile, incoming, manager,
                                            replace(request, whole_body=motion), observer=observer,
                                            keep_samples=self.keep_samples, **options)
            except Exception:
                self._stopped = True
                raise
        move["incoming_reference"], move["reference_query_audit"] = incoming, audit
        functional_options = (timed or preparation_mode != "auto" or self.preparation_s is not None
                              or explicit_foot and effective_path is not None)
        config = _planning_config(self.foot_path, self.allocation_mode,
                                  prepare_s if functional_options else self.preparation_s, self.source_startup,
                                  self.reference_continuation)
        if functional_options:
            config["planning_config"].update(effective_foot_path=asdict(effective_path) if effective_path is not None else None,
                preparation_mode=preparation_mode, preparation_s=None if preparation_mode == "none" else prepare_s,
                preparation_reference_mode=None if preparation_mode == "none" else "timed" if timed else "legacy")
        if limb.is_foot and (self.reference_continuation is not None
                             or foot_request is not None and foot_request.reference_continuation is not None):
            effective_continuation = foot_request.reference_continuation if foot_request is not None else None
            config["planning_config"]["effective_reference_continuation"] = (
                asdict(effective_continuation) if effective_continuation is not None else None)
        move.update(config)
        if self.dynamics is not None:
            move.setdefault("planning_config", {})["dynamics"] = asdict(self.dynamics)
        if explicit_foot and "planning_config" in move:
            move["planning_config"]["effective_foot_path"] = asdict(foot_request.path) if foot_request.path is not None else None
            move["planning_config"]["explicit_foot_request"] = True
        if geometry_check is not None:
            move["geometry_preflight"] = geometry_check
        if self.allocation_mode != "legacy":
            move["allocation_mode"] = self.allocation_mode
        self.last_transfer = move
        endpoint = self.measure()
        if (move["initial_state"] != before or move["initial_integration_state"] != integration
                or (endpoint["state"].finite and move["final_state"] != endpoint["state"])
                or np.asarray(move["final_integration_state"], dtype=float).tobytes()
                    != np.asarray(endpoint["integration_state"], dtype=float).tobytes()):
            self._stopped = True
            raise RuntimeError("Transfer evidence differs from the exact live source/terminal integration state")
        readiness = move["readiness"]
        if move["success"] and (move["status"] != "SUCCESS" or move["final_reference"] is None
                or not readiness.get("ready") or not math.isfinite(readiness.get("duration", 0.))
                or readiness.get("duration", 0.) + 1e-12 < .5
                or readiness.get("time") != float(data.time) or not endpoint["contacts_valid"]
                or dict(move["final_contacts"]) != endpoint["contacts"]
                or dict(move["final_reference"].contact_intent) != endpoint["contacts"]):
            move.update(success=False, status="CONTROL_FAILURE", reason="Native success lacked current sustained readiness/valid contacts")
        if contact_tracking:
            if move["success"]:
                target_frame = getattr(canonical_geometry(scene.region(target)), "hand_frame" if limb.is_hand else "foot_frame")
                error = _contact_handoff_error(model, move.get("final_reference_state"), move["final_reference"],
                    endpoint["contacts"], self.reference_state, limb, float(data.time), target_frame)
                if error is not None:
                    move.update(success=False, status="CONTROL_FAILURE", reason=error)
            # Only owner output can advance the session's reference history,
            # including the last completed interval on a failed native move.
            if move.get("final_reference_state") is not None:
                self.reference_state = move["final_reference_state"]
        if move["success"]:
            self.reference = move["final_reference"]
        else:
            self._stopped = True
        return move

    @execution_boundary
    def execute(self, spec, *, observer=None):
        """Continue the current source, stopping at the first rejected/failed move."""
        if not isinstance(spec, SequenceSpec):
            raise TypeError("spec must be a SequenceSpec")
        spec.validate(self.scene)
        if not self.initialized:
            raise RuntimeError("Initialize once before executing a skill sequence")
        initial = self.measure()
        moves, selections, boundaries, rows = [], [], [], []
        status, reason, failed = "SUCCESS", "Declared physical sequence complete", None
        if self._stopped:
            failure = self.last_transfer or self.initial_static or {}
            status, reason, failed = failure.get("status", "INITIALIZATION_FAILURE"), failure.get("reason", "Session failed"), 0
        else:
            for index, (limb, target) in enumerate(spec.moves):
                def bridge(row, display_model, display_data):
                    observer({**row, "move_index": index, "move_count": len(spec.moves)}, display_model, display_data)

                move = self.move(limb, target, observer=bridge if observer is not None else None)
                moves.append(move)
                selections.append({"move_index": index, "selection": self.last_selection})
                if index:
                    boundaries.append({"before_move_index": index - 1, "after_move_index": index,
                        "full_state_equal": moves[-2]["final_state"] == move["initial_state"],
                        "integration_state_equal": moves[-2]["final_integration_state"] == move["initial_integration_state"],
                        "reference_identity_equal": moves[-2]["final_reference"] is move["incoming_reference"]})
                rows.append({"move_index": index, "limb": limb, "target": target,
                             "source_contacts": dict(move["initial_state"].contact_configuration),
                             "final_contacts": dict(move["final_contacts"]), "steps": move["steps"],
                             "duration_s": move["duration_s"], "status": move["status"], "success": move["success"],
                             "readiness": move["readiness"]})
                if not move["success"]:
                    status, reason, failed = move["status"], move["reason"], index
                    break
        final = self.measure()
        pelvis_gain = (final["pelvis_world_m"][2] - initial["pelvis_world_m"][2]
                       if final["pelvis_world_m"] is not None and initial["pelvis_world_m"] is not None else None)
        com_gain = (final["climber_com_world_m"][2] - initial["climber_com_world_m"][2]
                    if final["climber_com_world_m"] is not None and initial["climber_com_world_m"] is not None else None)
        goals_match = all(final["contacts"].get(l) == h for l, h in spec.goal_contacts.items())
        rise_met = spec.min_pelvis_rise_m is None or (pelvis_gain is not None and pelvis_gain >= spec.min_pelvis_rise_m)
        success = (failed is None and len(moves) == len(spec.moves) and all(m["success"] for m in moves)
                   and final["contacts_valid"] and goals_match and rise_met)
        if failed is None and not success:
            status, reason = "GOAL_NOT_REACHED", "Moves completed but measured goal contacts, support or pelvis rise did not match"
        steps, duration = sum(m["steps"] for m in moves), sum(m["duration_s"] for m in moves)
        return {"kind": "climbing_skill_sequence", "spec": spec, "success": bool(success), "status": status, "reason": reason,
                "completed_moves": sum(bool(m["success"]) for m in moves), "failed_index": failed,
                "steps": steps, "duration_s": duration, "dt_s": float(self.model.opt.timestep),
                "initial_state": initial["state"], "final_state": final["state"],
                "initial_integration_state": initial["integration_state"], "final_integration_state": final["integration_state"],
                "initial_measurement": initial, "final_measurement": final, "pelvis_rise_m": pelvis_gain,
                "climber_com_rise_m": com_gain, "goal_contacts_match": goals_match, "min_pelvis_rise_met": rise_met,
                "final_contacts": final["contacts"], "final_contact_snapshot": final["contact_snapshot"],
                "final_reference": self.reference if success else None, "moves": moves, "candidates": selections,
                 "sequence_boundaries": boundaries, "macro_rows": rows,
                 "contact_trace": [initial["contacts"], *[dict(m["final_contacts"]) for m in moves]],
                  **({"final_reference_state": self.reference_state} if self.reference_state is not None else {}),
                 **_planning_config(self.foot_path, self.allocation_mode, self.preparation_s,
                                    self.source_startup, self.reference_continuation)}


@execution_boundary
def execute_skill_sequence(model, data, scene, profile, reference, manager, spec, *, foot_reference_mode="stock",
                           keep_samples=False, execution_mode="training", observer=None, allocation_mode="legacy",
                           foot_path: FootPathSpec | None = None, preparation_s=None,
                           source_startup: StaticStartupSpec | None = None,
                             reference_continuation: ContactContinuationSpec | None = None, reference_state=None,
                             dynamics: DynamicsSpec | None = None):
    """Continue an already initialized source; never admit/reset a live episode."""
    manager.require_session(model, data, scene)
    session = NativeClimbingSession.__new__(NativeClimbingSession)
    from .whole_body_control import current_dynamics
    dynamics = current_dynamics() if dynamics is None else dynamics
    if dynamics is not None and reference_state is None:
        raise ValueError("Dynamics continuation requires its exact previously accepted reference/torque history")
    session._bind(model, data, scene, profile, None, None, foot_reference_mode=foot_reference_mode,
                  execution_mode=execution_mode, keep_samples=keep_samples, allocation_mode=allocation_mode,
                  **({"foot_path": foot_path} if foot_path is not None else {}),
                  **({"preparation_s": preparation_s} if preparation_s is not None else {}),
                  **({"source_startup": source_startup} if source_startup is not None else {}),
                  **({"reference_continuation": reference_continuation} if reference_continuation is not None else {}),
                  **({"dynamics": dynamics} if dynamics is not None else {}))
    session.reference, session.manager, session.initialized = reference, manager, True
    if getattr(foot_path, "tracking_mode", None) == "contact":
        from .contact_motion import initialize_contact_reference
        session.reference_state = (reference_state if reference_state is not None else
            initialize_contact_reference(model, data.qpos, reference.qpos, np.zeros(model.nv),
                                         manager.contact_configuration(), time_s=float(data.time)))
    return session.execute(spec, observer=observer)


def run_skill_sequence(spec, profile=None, timestep=.002, *, fixture="two_level", foot_reference_mode="stock",
                       keep_samples=False, execution_mode="training", observer=None, task=None, allocation_mode="legacy",
                       foot_path: FootPathSpec | None = None, preparation_s=None,
                       source_startup: StaticStartupSpec | None = None,
                        reference_continuation: ContactContinuationSpec | None = None, dynamics: DynamicsSpec | None = None):
    """Own one fresh episode. Use the session API instead for per-move taps."""
    session = NativeClimbingSession(profile, timestep, fixture=fixture, foot_reference_mode=foot_reference_mode,
                                    execution_mode=execution_mode, keep_samples=keep_samples, task=task,
                                    **({"allocation_mode": allocation_mode} if allocation_mode != "legacy" else {}),
                                    **({"foot_path": foot_path} if foot_path is not None else {}),
                                    **({"preparation_s": preparation_s} if preparation_s is not None else {}),
                                    **({"source_startup": source_startup} if source_startup is not None else {}),
                                     **({"reference_continuation": reference_continuation} if reference_continuation is not None else {}),
                                     **({"dynamics": dynamics} if dynamics is not None else {}))
    spec.validate(session.scene)
    session.initialize(observer=observer)
    result = session.execute(spec, observer=observer)
    return {**result, "fixture_inputs": session.fixture_inputs, "profile": session.profile.to_dict(),
             "initial_static": session.initial_static, "foot_reference_mode": foot_reference_mode,
             "execution_mode": execution_mode, **({"allocation_mode": allocation_mode} if allocation_mode != "legacy" else {}),
             **_planning_config(foot_path, allocation_mode, preparation_s, source_startup, reference_continuation)}
