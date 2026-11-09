"""Two baseline-designed resting geometries, not admitted physical stances.

``layout_design`` and ``resting_scene`` use pure arithmetic, without saved inputs.
``make_resting_fixture`` only compiles the shared MJCF and allocates fresh data;
it never evaluates contacts, forces, admission, or a changed-profile retarget.
Forces, effort, equilibrium, collision freedom and transitions are unmeasured.
"""
from __future__ import annotations

import hashlib
import math
import xml.etree.ElementTree as ET

from .contact_geometry import HAND_SITE_OFFSET
from .mjcf_builder import build_mjcf
from .schema import Affordance, BoulderScene, ClimberProfile, ContactRegion, Limb, SourceType, WallSurface

__all__ = ["layout_design", "resting_scene", "make_resting_fixture"]


def layout_design(layout: str) -> dict:
    """Return fresh JSON values for ``symmetric`` or ``asymmetric`` geometry.

    Positions are world metres, quaternions are wxyz, and ``joints`` contains all
    25 hinge coordinates in radians. ``analytic_points`` groups bilateral points
    under ``left``/``right``; sole corners are four world points per foot.
    ``foot_rotations`` contains world shoe SO(3) matrices, not edging labels.
    Posture degrees distinguish actual hinge coordinates from sagittal leg angles.
    Gaps describe named components only, not an exhaustive collision certificate.
    """
    if not isinstance(layout, str) or layout not in ("symmetric", "asymmetric"):
        raise ValueError("Require resting layout 'symmetric' or 'asymmetric'")
    profile = ClimberProfile("baseline")
    u, f = profile.upper_arm_length, profile.forearm_length
    t, s = profile.thigh_length, profile.shin_length
    hip_x = .85 * profile.hip_width / 2.
    hip_drop, shoulder_height = .049, .4145
    hand_radius, foot_tangent = .020, .010
    # Toe ellipsoid: .105 + .038 - .090 = .053 beyond the foot END site.
    toe_beyond_end, toe_clearance = .053, .012
    foot_depth = toe_beyond_end + foot_tangent + toe_clearance
    hand_y = -hand_radius - (hand_radius + HAND_SITE_OFFSET)
    foot_y = -foot_depth + foot_tangent
    # Original analytic seed, without its later one-micrometre compression.
    source_top = (1.10 - hip_drop - t * math.cos(.45)
                  + .020 * math.sin(.45 - .90) - s * math.cos(.45 - .90) - .036)
    p, e = 1.90, .30
    root = [0., hand_y - (u * math.sin(p) + f * math.sin(p + e) + .040),
            source_top + hip_drop + .036 + .55 * (t + s)]
    psi = math.radians(12.) if layout == "asymmetric" else 0.
    cp, sp = math.cos(psi), math.sin(psi)
    joints = {"waist_yaw": -psi, "waist_pitch": 0., "waist_roll": 0.}
    points = {"pelvis": root.copy(), **{name: {} for name in (
        "shoulders", "elbows", "wrists", "hands", "hips", "knees", "ankles",
        "foot_sites", "shoe_centers", "sole_corners")}}
    rotations, holds, gaps, sagittal_degrees = {}, [], {}, {}
    for side, sign in (("left", -1.), ("right", 1.)):
        joints.update({f"{side}_{name}": value for name, value in (
            ("shoulder_pitch", p), ("shoulder_roll", 0.), ("shoulder_yaw", 0.),
            ("elbow", e), ("wrist", math.pi / 2. - p - e))})
        # Root yaw and opposite waist yaw cancel above the vertical spine offset.
        shoulder = [sign * profile.shoulder_width / 2., root[1], root[2] + shoulder_height]
        elbow = [shoulder[0], shoulder[1] + u * math.sin(p), shoulder[2] - u * math.cos(p)]
        wrist = [elbow[0], elbow[1] + f * math.sin(p + e), elbow[2] - f * math.cos(p + e)]
        hand = [wrist[0], wrist[1] + .040, wrist[2]]
        hip = [sign * hip_x * cp, root[1] + sign * hip_x * sp, root[2] - hip_drop]
        top = source_top + (.07 * (t + s) if layout == "asymmetric" and side == "left" else 0.)
        dy, dz = foot_y - .090 - hip[1], top + .036 - hip[2]
        length, delta = math.hypot(.020, s), math.atan2(.020, s)
        gamma = math.acos((dy * dy + dz * dz - t * t - length * length) / (2. * t * length))
        k = gamma + delta
        h = math.atan2(dy, -dz) + math.atan2(length * math.sin(gamma), t + length * math.cos(gamma))
        # Rx(a) Ry(b) Rz(c) = Rz(-psi) Rx(h), so the global leg plane is sagittal.
        joints.update({f"{side}_{name}": value for name, value in (
            ("hip_pitch", math.atan2(cp * math.sin(h), math.cos(h))),
            ("hip_roll", math.asin(-sp * math.sin(h))),
            ("hip_yaw", math.atan2(-sp * math.cos(h), cp)),
            ("knee", k), ("ankle_pitch", k - h), ("ankle_roll", 0.))})
        knee = [hip[0], hip[1] + t * math.sin(h), hip[2] - t * math.cos(h)]
        ankle = [knee[0], knee[1] + .020 * math.cos(h - k) + s * math.sin(h - k),
                 knee[2] + .020 * math.sin(h - k) - s * math.cos(h - k)]
        foot = [ankle[0], ankle[1] + .090, ankle[2] - .025]
        shoe = [ankle[0], ankle[1] + .035, ankle[2] - .018]
        corners = [[shoe[0] + x * .040, shoe[1] + y * .095, shoe[2] - .018]
                   for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        for name, value in (("shoulders", shoulder), ("elbows", elbow), ("wrists", wrist),
                            ("hands", hand), ("hips", hip), ("knees", knee), ("ankles", ankle),
                            ("foot_sites", foot), ("shoe_centers", shoe), ("sole_corners", corners)):
            points[name][side] = value
        rotations[side] = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
        for kind, center, shape, size, affordance in (
                ("hand", [hand[0], hand[1] + hand_radius + HAND_SITE_OFFSET, hand[2]],
                 "sphere", [hand_radius], "GRASP"),
                ("foot", [foot[0], foot[1] - foot_tangent, shoe[2] - .018 - .030],
                 "box", [.060, foot_depth, .030], "STEP")):
            holds.append({"id": f"{side}_{kind}", "center": center, "shape": shape, "size": size,
                          "normal": [0., -1., 0.], "friction": .9, "grip_quality": 1.,
                          "affordances": [affordance]})
        gaps[side] = {"visual_toe_wall": -(foot[1] + toe_beyond_end),
                      "physical_shoe_wall": -(shoe[1] + .095),
                      "palm_wall": -(hand[1] + .006), "fingers_wall": -(hand[1] + .018),
                      "sole_to_top": corners[0][2] - top}
        sagittal_degrees[side] = math.degrees(h)
    return {"schema": "resting_layout_design_v1", "id": f"resting_{layout}_v1", "layout": layout,
            "design_profile": profile.to_dict(), "root_position": root,
            "root_quaternion": [math.cos(psi / 2.), 0., 0., math.sin(psi / 2.)],
            "joints": joints, "contacts": {limb.value: limb.value.lower() for limb in Limb},
            "holds": holds, "analytic_points": points, "foot_rotations": rotations,
            "posture_degrees": {"joints": {name: math.degrees(value) for name, value in joints.items()},
                                "pelvis_yaw": math.degrees(psi), "sagittal_hip_pitch": sagittal_degrees},
            "construction": {"source_foothold_top_z_m": source_top, "hip_ankle_drop_fraction": .55,
                             "left_step_m": .07 * (t + s) if layout == "asymmetric" else 0.,
                             "foot_half_depth_components_m": {"visual_toe_beyond_end": toe_beyond_end,
                                 "site_tangent_offset": foot_tangent, "toe_wall_clearance": toe_clearance}},
            "gaps_m": gaps, "geometry_only": True, "source_admitted": False,
            "physical_validated": False, "mjx_validated": False, "native_steps": 0,
            "force_solves": 0, "source_compression_m": 0., "force_and_effort": "UNMEASURED"}


def resting_scene(layout: str) -> BoulderScene:
    """Return the fixed baseline world: four supports, no targets or route."""
    design = layout_design(layout)
    regions = tuple(ContactRegion(
        id=hold["id"], source_type=SourceType.HOLD, position=tuple(hold["center"]),
        normal=tuple(hold["normal"]), friction=hold["friction"],
        affordances=frozenset(Affordance(value) for value in hold["affordances"]),
        radius=hold["size"][0], grip_quality=hold["grip_quality"],
        half_size=tuple(hold["size"]) if hold["shape"] == "box" else None)
        for hold in design["holds"])
    return BoulderScene(
        coordinate_system="right-handed: x lateral, y into wall, z up; metres", scale=1.,
        walls=(WallSurface("resting_wall", (0., .05, 1.5), (1.15, .05, 1.5)),),
        contact_regions=regions,
        start_configuration={Limb(limb): hold for limb, hold in design["contacts"].items()},
        metadata={"layout_id": design["id"], "scope": "Geometry only; forces and effort unmeasured"})


def make_resting_fixture(profile=None, timestep=.002, *, layout="symmetric"):
    """Compile (model, fresh data, fixed scene, profile, unadmitted seed, metadata).

    The standard builder owns body, shoe, motor, ROM, friction and point-grasp
    geometry. Its 32/31/25 free-root ABI and four inactive hand connects are shared
    XML structure only, not MJX validation. A changed profile never relocates holds
    or changes the baseline-designed seed, even if that seed violates its ROM.
    No kinematics or force evaluation is performed here; data is not seeded.
    """
    if type(timestep) not in (int, float) or timestep not in (.001, .002):
        raise ValueError("Require a 1 or 2 ms resting fixture clock")
    profile = ClimberProfile("baseline") if profile is None else profile
    if not isinstance(profile, ClimberProfile):
        raise ValueError("Require a ClimberProfile")
    design = layout_design(layout)
    scene = resting_scene(layout)
    tree = ET.fromstring(build_mjcf(scene, profile))
    tree.find("option").attrib.update(timestep=str(float(timestep)), iterations="100", tolerance="1e-10")
    xml = ET.tostring(tree, encoding="unicode")
    import mujoco

    model = mujoco.MjModel.from_xml_string(xml)
    seed = model.qpos0.copy()
    seed[:7] = (*design["root_position"], *design["root_quaternion"])
    for name, value in design["joints"].items():
        seed[int(model.joint(name).qposadr[0])] = value
    data = mujoco.MjData(model)
    data.eq_active[:] = False
    data.ctrl[:] = 0.
    metadata = {"fixture": design["id"], "layout_id": design["id"], "layout_design": design,
                "profile": profile.to_dict(), "design_profile": design["design_profile"],
                "scene": scene.to_dict(), "seed_qpos": tuple(float(value) for value in seed),
                "timestep_s": float(timestep), "mjcf_xml": xml,
                "model_xml_sha256": hashlib.sha256(xml.encode()).hexdigest(),
                "geometry_only": True, "source_admitted": False, "physical_validated": False,
                "mjx_validated": False, "native_steps": 0, "force_solves": 0,
                "source_compression_m": 0., "force_and_effort": "UNMEASURED",
                "seed_scope": "Baseline-designed coordinates; no profile retarget or contact admission"}
    return model, data, scene, profile, seed, metadata
