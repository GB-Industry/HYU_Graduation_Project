"""Contact-aware whole-body motion planning above the maintained native owners.

Plans are geometry/static-load estimates, never native success. The unactuated
root is reference metadata only; real movement uses bounded hinge impedance.
"""
from dataclasses import dataclass, replace
import hashlib
import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .ascending_sequence import foot_motion, make_ascending_fixture
from .contact_geometry import Frame, canonical_geometry
from .execution import execution_scope
from .foot_transfer import FootRequest
from .mjcf_builder import build_mjcf
from .motion_support import estimate_support_torques
from .reference_candidates import choose_hand_reference
from .schema import ClimberProfile, Limb
from .static_state import _integration_state
from .support_allocation import support_allocation_scope
from .transfers import TransferRequest, execute_transfer, make_transfer_fixture
from .whole_body_motion import WholeBodyMotion, plan_timed_preparation, prepare_whole_body, reference_frames


@dataclass(frozen=True)
class NaturalMotionSpec:
    preparation_s: float = 3.
    hand_reach_s: float = 6.
    foot_reach_s: float = 3.
    stance_shift_fraction: float = .25
    hand_body_rise_fraction: float = .6
    yaw_rad: float = math.radians(4.)

    def __post_init__(self):
        for name in ("preparation_s", "hand_reach_s", "foot_reach_s"):
            if type(getattr(self, name)) not in (int, float) or not 0 < getattr(self, name) <= 20:
                raise ValueError("Require bounded positive natural movement durations")
        if not 0 <= self.stance_shift_fraction <= .5 or not 0 <= self.hand_body_rise_fraction <= 1 or not 0 <= self.yaw_rad <= math.pi / 12:
            raise ValueError("Invalid geometry-based coordination policy")


def visible_wall_clearance(model, data, scene):
    """Signed wall half-space clearance for ALL visible rig geoms, masks aside.

    Kinematics must already be fresh on caller-owned data. This is a visual/body
    geometry guard, not a new native force or contact measurement.
    """
    root, minimum = model.body("climber_root").id, math.inf
    for geom in range(model.ngeom):
        if model.body_rootid[model.geom_bodyid[geom]] != root:
            continue
        rotation, size = data.geom_xmat[geom].reshape(3, 3), model.geom_size[geom]
        for wall in scene.walls:
            normal = np.asarray(wall.normal)
            axes = normal @ rotation
            kind = model.geom_type[geom]
            if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
                extent = size[0]
            elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
                extent = size[0] + abs(axes[2]) * size[1]
            elif kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
                extent = np.linalg.norm(axes * size)
            elif kind == mujoco.mjtGeom.mjGEOM_BOX:
                extent = np.abs(axes) @ size
            else:
                extent = model.geom_rbound[geom]
            surface = np.asarray(wall.center) + normal * (np.abs(normal) @ wall.size)
            minimum = min(minimum, float((data.geom_xpos[geom] - surface) @ normal - extent))
    return minimum


def make_natural_fixture(profile=None, timestep=.002, *, fixture="high_reach"):
    profile = ClimberProfile("baseline") if profile is None else profile
    if timestep not in (.001, .002) or fixture not in ("historical", "high_reach"):
        raise ValueError("Require an explicit natural fixture and 1/2 ms clock")
    if fixture == "historical":
        model, data, scene, profile, seed, metadata = make_ascending_fixture(profile, timestep)
        xml = build_mjcf(scene, profile)
        tree = ET.fromstring(xml)
        tree.find("option").attrib.update(timestep=str(timestep), iterations="100", tolerance="1e-10")
        xml = ET.tostring(tree, encoding="unicode")
        route = ((Limb.RIGHT_HAND, "reach_target"), (Limb.LEFT_FOOT, "foot_target"), (Limb.LEFT_HAND, "left_reach_target"))
    else:
        model, _, scene, _, _ = make_transfer_fixture(timestep, profile=ClimberProfile("geometry_reference"))
        seed = model.qpos0.copy()
        seed[:3] = (0., -.38, 1.10)
        seed[int(model.joint("waist_pitch").qposadr[0])] = .20
        for side in ("left", "right"):
            angles = dict(hip_pitch=.45, knee=.90, ankle_pitch=.45,
                shoulder_pitch=1.95, elbow=.35, wrist=math.pi / 2. - 2.50)
            for name, angle in angles.items():
                seed[int(model.joint(f"{side}_{name}").qposadr[0])] = angle
        scratch = mujoco.MjData(model)
        scratch.qpos[:] = seed
        mujoco.mj_kinematics(model, scratch)
        # Keep intended palms in front of the wall, not on its invisible back
        # side. Some proxy limb geoms have disabled collision masks.
        seed[1] += -.075 - max(scratch.site(l.value.lower() + "_site").xpos[1]
            for l in (Limb.LEFT_HAND, Limb.RIGHT_HAND))
        scratch.qpos[:] = seed
        mujoco.mj_kinematics(model, scratch)
        regions = []
        for limb in Limb:
            region = scene.region(scene.start_configuration[limb])
            if limb.is_hand:
                point = scratch.site(limb.value.lower() + "_site").xpos
                center = point - np.asarray(region.normal) * (region.radius + .006)
            else:
                shoe = model.geom(limb.value.lower() + "_geom")
                center = scratch.geom(shoe.id).xpos.copy()
                site = scratch.site(limb.value.lower() + "_site").xpos
                center[:2] = site[:2] - (scratch.geom(shoe.id).xmat.reshape(3, 3) @ (0., .01, 0.))[:2]
                center[2] -= shoe.size[2] + region.half_size[2]
            regions.append(replace(region, position=tuple(center)))
        sources = {r.id: r for r in regions}
        for limb, name in ((Limb.RIGHT_HAND, "reach_target"), (Limb.LEFT_HAND, "left_reach_target")):
            source = sources[scene.start_configuration[limb]]
            sign = 1. if limb == Limb.RIGHT_HAND else -1.
            regions.append(replace(source, id=name, position=tuple(np.asarray(source.position) + (sign * .04, 0., .10))))
        for limb, name in ((Limb.LEFT_FOOT, "foot_target"), (Limb.RIGHT_FOOT, "right_foot_target")):
            source = sources[scene.start_configuration[limb]]
            sign = -1. if limb == Limb.LEFT_FOOT else 1.
            regions.append(replace(source, id=name, position=tuple(np.asarray(source.position) + (sign * .12, 0., .082))))
        scene = replace(scene, contact_regions=tuple(regions),
            goal_regions=("reach_target", "left_reach_target", "foot_target", "right_foot_target"))
        tree = ET.fromstring(build_mjcf(scene, profile))
        tree.find("option").attrib.update(timestep=str(timestep), iterations="100", tolerance="1e-10")
        xml = ET.tostring(tree, encoding="unicode")
        model = mujoco.MjModel.from_xml_string(xml)
        # One fixed baseline-designed world; changed morphologies solve their
        # source against it instead of moving holds to manufacture reachability.
        from .contact_ik import solve_contact_pose
        solved = solve_contact_pose(model, scene, profile, seed, scene.start_configuration)
        if not solved.admitted:
            raise ValueError("Natural source geometry unresolved: " + solved.reason)
        seed = np.asarray(solved.qpos).copy()
        # A declared 1 micrometre source compression avoids a zero-gap collision
        # classification ambiguity. Forces still come solely from native physics.
        seed[2] -= 1e-6
        data = mujoco.MjData(model)
        route = ((Limb.LEFT_FOOT, "foot_target"), (Limb.RIGHT_HAND, "reach_target"),
                 (Limb.RIGHT_FOOT, "right_foot_target"), (Limb.LEFT_HAND, "left_reach_target"))
        metadata = dict(fixture="natural_high_reach_v1", world_design_profile=ClimberProfile("geometry_reference").to_dict(),
            source_compression_m=1e-6, source_tangential_offset_m=.01)
    metadata = dict(metadata, mjcf_xml=xml, model_xml_sha256=hashlib.sha256(xml.encode()).hexdigest(),
        profile=profile.to_dict(), scene=scene.to_dict(), seed_qpos=tuple(seed), timestep_s=timestep,
        route=[(limb.value, target) for limb, target in route])
    return model, data, scene, profile, seed, metadata


def plan_natural_transfer(model, data, scene, profile, reference, manager, request, spec=NaturalMotionSpec()):
    """Bounded geometry/static-force candidates; never step or adopt a pose."""
    before = _integration_state(model, data).tobytes()
    root, frames = reference_frames(model, reference.qpos)
    moving = request.limb
    target = canonical_geometry(scene.region(request.target))
    target_frame = target.hand_frame if moving.is_hand else target.foot_frame
    supports = {limb: hold for limb, hold in reference.contact_intent.items() if limb != moving}
    stance_feet = [limb for limb in supports if limb.is_foot]
    centroid = np.mean([frames[limb].position for limb in stance_feet], axis=0)
    horizontal = centroid - root.position
    horizontal[2] = 0.
    shift = spec.stance_shift_fraction * horizontal
    if moving.is_foot:
        shift[1] = 0.  # Hip approach accompanies the later leg push/hand reach.
    bound = .05 * profile.leg_reach
    if np.linalg.norm(shift) > bound:
        shift *= bound / np.linalg.norm(shift)
    rise = min(spec.hand_body_rise_fraction * max(0., target_frame.position[2] - frames[moving].position[2]),
        .075 * profile.leg_reach) if moving.is_hand else 0.
    sign = 1. if moving in (Limb.RIGHT_HAND, Limb.RIGHT_FOOT) else -1.
    waist = {name: float(reference.qpos[int(model.joint(name).qposadr[0])])
             for name in ("waist_yaw", "waist_pitch", "waist_roll")}
    candidates = []
    selected = None
    if moving.is_hand:
        choices = [(scale, angle, scale * rise, approach) for approach in (1., 0., -.5, -1.)
            for scale in (1., .8, .6) for angle in (sign * spec.yaw_rad, 0.)]
    else:
        assistance = min(.36 * max(0., target_frame.position[2] - frames[moving].position[2]), .04 * profile.leg_reach)
        choices = [(scale, 0., height, 1.) for height in (0., assistance) for scale in (1., .8, .6)]
    with support_allocation_scope("constrained"):
        for scale, angle, height, approach in choices:
            c, s = math.cos(angle), math.sin(angle)
            rotation = np.asarray(((c, -s, 0.), (s, c, 0.), (0., 0., 1.))) @ root.rotation
            position = np.asarray(root.position) + scale * shift + (0., 0., height)
            position[1] = root.position[1] + approach * scale * shift[1]
            target_waist = {**waist, "waist_pitch": waist["waist_pitch"] - (scale * .035 if moving.is_hand else 0.),
                "waist_yaw": waist["waist_yaw"] - .5 * angle}
            motion = WholeBodyMotion(Frame(tuple(position), tuple(map(tuple, rotation))), target_waist,
                spec.preparation_s, "timed", "climber")
            if moving.is_hand:
                # Lateral transfer precedes release; leg push/hip approach and
                # torso rotation accompany the detached hand's upward reach.
                preparation = np.asarray(root.position) + scale * shift
                preparation[1:] = root.position[1:]
                motion = replace(motion, root_target=Frame(tuple(preparation), root.rotation),
                    waist_target=waist, hand_normal_cone_rad=math.radians(15.),
                    reach_root_target=Frame(tuple(position), tuple(map(tuple, rotation))),
                    reach_waist_target=target_waist)
            row = dict(scale=scale, yaw_rad=angle, wall_approach_fraction=approach, root_target=motion.root_target, feasible=False)
            candidates.append(row)
            try:
                _, path, endpoint = prepare_whole_body(model, scene, profile, reference, motion,
                    **(dict(hand_target=target_frame, limb=moving, target=request.target) if moving.is_hand else {}))
                reach_path = ()
                reach_timing = None
                if moving.is_hand:
                    from .contact_ik import solve_hand_reference
                    from .whole_body_motion import coordinated_reach_path, hand_release_frames
                    _, clear = hand_release_frames(model, path[-1], moving)
                    detached = solve_hand_reference(model, path[-1], moving, clear)
                    if not detached.converged:
                        raise ValueError("Hand release geometry unresolved: " + detached.reason)
                    reach_path = coordinated_reach_path(model, scene, profile, detached.qpos,
                        reference.contact_intent, motion, moving, request.target, target_frame,
                        spec.hand_reach_s, .02, frames)
                    side = "left" if moving == Limb.LEFT_HAND else "right"
                    arm_q = model.jnt_qposadr[[model.joint(f"{side}_{n}").id
                        for n in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist")]]
                    timing_path = [np.asarray(p).copy() for p in reach_path]
                    for pose in timing_path:
                        pose[arm_q] = np.asarray(detached.qpos)[arm_q]
                    reach_timing = plan_timed_preparation(model, timing_path, spec.hand_reach_s, float(model.opt.timestep))
                    if not reach_timing.feasible:
                        failure = ValueError("Coordinated reach timing unresolved: " + reach_timing.reason)
                        failure.metadata = dict(reach_timing.failure or {})
                        raise failure
                if moving.is_foot:
                    from .whole_body_reference import solve_whole_body_reference
                    endpoint = solve_whole_body_reference(model, scene, profile, path[-1],
                        {**reference.contact_intent, moving: request.target}, root_target=motion.root_target,
                        waist_target=target_waist, support_frames={**frames, moving: target_frame})
                    if not endpoint.converged:
                        raise ValueError("Flat-foot landing geometry unresolved: " + endpoint.reason)
                peak = 0.
                check = mujoco.MjData(model)
                for pose in (*path, *reach_path, endpoint.qpos):
                    check.qpos[:] = pose
                    mujoco.mj_kinematics(model, check)
                    if visible_wall_clearance(model, check, scene) < .001:
                        raise ValueError("Visible limb crosses the wall despite native collision masks")
                    allocation = estimate_support_torques(model, scene, profile, pose, supports,
                        **manager._capacity_kwargs(supports), allocation_mode="constrained", motor_reserve_fraction=.02)
                    peak = max(peak, allocation["allocation_diagnostics"]["motor_utilization_max"])
                if peak > .98 + 1e-8:
                    raise ValueError("Insufficient estimated motor reserve for coordinated support")
                timing = plan_timed_preparation(model, path, motion.prepare_s, float(model.opt.timestep),
                    initial_qref=reference.qpos, initial_qdref=np.zeros(model.nv))
                if not timing.feasible:
                    raise ValueError(timing.reason)
                row.update(feasible=True, estimated_motor_utilization=peak, motor_reference=timing.metadata,
                    landing_geometry_checked=True,
                    reach_timing_scope="Body motors only; free-arm tracking requires bounded online execution",
                    coordinated_reach=None if reach_timing is None else reach_timing.metadata)
                selected = motion
                break
            except (ValueError, np.linalg.LinAlgError) as error:
                row["reason"] = str(error)
                row["failure"] = getattr(error, "metadata", None)
    if before != _integration_state(model, data).tobytes():
        raise RuntimeError("Natural planning changed the live integration state")
    return selected, dict(feasible=selected is not None, candidates=candidates, native_steps=0,
        scope="Sampled geometry, estimated support and bounded motor timing only; no native movement qualification")


def execute_natural_move(session, limb, target, *, policy="natural", spec=NaturalMotionSpec()):
    """Reuse the maintained transfer owners with exact stopped reference handoff."""
    if policy not in ("baseline", "natural") or not session.initialized or session._stopped:
        raise ValueError("Require an initialized nonfailed session and explicit movement policy")
    model, data, scene, profile, manager = session.model, session.data, session.scene, session.profile, session.manager
    incoming = session.reference
    before = tuple(_integration_state(model, data))
    if session.last_transfer is not None and (before != session.last_transfer["final_integration_state"]
            or incoming is not session.last_transfer["final_reference"]):
        raise RuntimeError("Natural movement boundary changed native state or accepted reference")
    contacts = dict(manager.contact_configuration())
    foot = None
    if limb.is_foot:
        source = canonical_geometry(scene.region(contacts[limb])).foot_frame
        goal = canonical_geometry(scene.region(target)).foot_frame
        foot = FootRequest(limb, contacts[limb], target,
            lift_m=max(0., goal.position[2] - source.position[2]) + .02, airborne_pitch_rad=-.25,
            reach_s=spec.foot_reach_s)
    request = TransferRequest(limb, contacts[limb], target, contacts,
        support_contacts={l: h for l, h in contacts.items() if l != limb},
        hand_reach_s=spec.hand_reach_s, foot_request=foot)
    if policy == "baseline":
        if limb.is_hand:
            duration = 2. if session.fixture_inputs["fixture"] == "ascending_stage5.3" else spec.preparation_s
            selection = choose_hand_reference(model, data, scene, profile, incoming, manager, request, prepare_s=duration)
            motion, evidence = selection.motion, selection
        else:
            duration = 4. if session.fixture_inputs["fixture"] == "ascending_stage5.3" else spec.preparation_s
            motion, evidence = foot_motion(model, data, scene, profile, request, duration), None
    else:
        motion, evidence = plan_natural_transfer(model, data, scene, profile, incoming, manager, request, spec)
    if motion is None:
        session._stopped = True
        return dict(success=False, status="NATURAL_PLAN_UNRESOLVED", reason="No admitted coordinated whole-body candidate",
            steps=0, duration_s=0., planning=evidence, incoming_reference=incoming, final_reference=None,
            initial_integration_state=before, final_integration_state=before)
    with execution_scope(session.execution_mode, model), support_allocation_scope(session.allocation_mode):
        result = execute_transfer(model, data, scene, profile, incoming, manager, replace(request, whole_body=motion), keep_samples=False)
    result.update(planning=evidence, incoming_reference=incoming)
    session.last_transfer = result
    session._stopped = not result["success"]
    if result["success"]:
        session.reference = result["final_reference"]
    return result
