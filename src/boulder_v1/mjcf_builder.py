from __future__ import annotations

from html import escape

from .schema import Affordance, BoulderScene, ClimberProfile, Limb, SourceType

END_EFFECTOR_SITES: dict[Limb, str] = {
    Limb.LEFT_HAND: "left_hand_site",
    Limb.RIGHT_HAND: "right_hand_site",
    Limb.LEFT_FOOT: "left_foot_site",
    Limb.RIGHT_FOOT: "right_foot_site",
}
END_EFFECTOR_SITE_NAMES: tuple[str, ...] = tuple(END_EFFECTOR_SITES.values())


def get_grasp_equality_name(limb: Limb, region_id: str) -> str:
    return f"grasp_{limb.value.lower()}_{region_id}"


def _f(v: float) -> str:
    return f"{v:.6g}"


def _range(lo: float, hi: float, scale: float) -> str:
    return f"{_f(lo * scale)} {_f(hi * scale)}"


def build_mjcf(scene: BoulderScene, profile: ClimberProfile) -> str:
    """Generate a reduced-DoF humanoid MJCF for Prototype v1.

    Prototype topology is intentionally smaller than the final 23–27 DoF design.
    It exists to validate scene/profile bindings before RL.
    """
    p = profile
    torso_radius = 0.10
    limb_radius = 0.045
    body_density = 650.0 * p.mass_scale
    strength = 65.0 * p.strength_scale
    torso_strength = 85.0 * p.strength_scale

    wall_xml = []
    for wall in scene.walls:
        x, y, z = wall.center
        sx, sy, sz = wall.size
        wall_xml.append(
            f'<body name="{escape(wall.id)}" pos="{_f(x)} {_f(y)} {_f(z)}">'
            f'<geom name="{escape(wall.id)}_geom" type="box" size="{_f(sx)} {_f(sy)} {_f(sz)}" '
            f'friction="{_f(wall.friction)} 0.05 0.005" rgba="0.65 0.65 0.68 1"/>'
            f'</body>'
        )

    contact_xml = []
    for region in scene.contact_regions:
        if region.source_type == SourceType.WALL:
            continue
        x, y, z = region.position
        contact_xml.append(
            f'<body name="contact_{escape(region.id)}" pos="{_f(x)} {_f(y)} {_f(z)}">'
            f'<geom name="geom_{escape(region.id)}" type="sphere" size="{_f(region.radius)}" '
            f'friction="{_f(region.friction)} 0.05 0.005" rgba="0.25 0.45 0.8 1"/>'
            f'<site name="site_{escape(region.id)}" size="0.016" rgba="1.0 0.82 0.1 0.9"/>'
            f'</body>'
        )

    shoulder_x = p.shoulder_width / 2.0
    hip_x = p.hip_width / 2.0
    torso_half = p.torso_length / 2.0
    ua, fa, th, sh = p.upper_arm_length, p.forearm_length, p.thigh_length, p.shin_length

    # 14 actuated DoF: torso 2, shoulders 2x2, elbows 2, hips 2x2, knees 2.
    character_xml = f'''
    <body name="climber_root" pos="0 -0.55 1.55">
      <freejoint name="root"/>
      <inertial pos="0 0 0" mass="{_f(1.5 * p.mass_scale)}" diaginertia="{_f(0.02 * p.mass_scale)} {_f(0.02 * p.mass_scale)} {_f(0.02 * p.mass_scale)}"/>
      <body name="climber">
        <joint name="torso_pitch" type="hinge" axis="1 0 0" range="{_range(-28, 28, p.rom_scale)}" damping="3"/>
        <joint name="torso_roll" type="hinge" axis="0 1 0" range="{_range(-24, 24, p.rom_scale)}" damping="3"/>
        <geom name="torso_geom" type="capsule" fromto="0 0 {_f(-torso_half)} 0 0 {_f(torso_half)}" size="{_f(torso_radius)}" density="{_f(body_density)}"/>

      <body name="left_upper_arm" pos="{_f(-shoulder_x)} 0 {_f(torso_half * 0.72)}">
        <joint name="left_shoulder_pitch" axis="1 0 0" range="{_range(-120, 150, p.rom_scale)}" damping="1.5"/>
        <joint name="left_shoulder_roll" axis="0 1 0" range="{_range(-110, 110, p.rom_scale)}" damping="1.5"/>
        <geom type="capsule" fromto="0 0 0 0 0 {_f(-ua)}" size="{_f(limb_radius)}" density="{_f(body_density * 0.72)}"/>
        <body name="left_forearm" pos="0 0 {_f(-ua)}">
          <joint name="left_elbow" axis="1 0 0" range="{_range(0, 145, p.rom_scale)}" damping="1.2"/>
          <geom type="capsule" fromto="0 0 0 0 0 {_f(-fa)}" size="{_f(limb_radius * 0.88)}" density="{_f(body_density * 0.62)}"/>
          <body name="left_hand" pos="0 0 {_f(-fa)}">
            <geom type="sphere" size="0.055" density="{_f(body_density * 0.45)}"/>
            <site name="left_hand_site" pos="0 0 -0.04" size="0.024" rgba="0.92 0.22 0.20 0.9" type="sphere"/>
            <site name="left_grasp_site" pos="0 0 -0.04" size="0.024" rgba="0.92 0.22 0.20 0.9" type="sphere"/>
          </body>
        </body>
      </body>

      <body name="right_upper_arm" pos="{_f(shoulder_x)} 0 {_f(torso_half * 0.72)}">
        <joint name="right_shoulder_pitch" axis="1 0 0" range="{_range(-120, 150, p.rom_scale)}" damping="1.5"/>
        <joint name="right_shoulder_roll" axis="0 1 0" range="{_range(-110, 110, p.rom_scale)}" damping="1.5"/>
        <geom type="capsule" fromto="0 0 0 0 0 {_f(-ua)}" size="{_f(limb_radius)}" density="{_f(body_density * 0.72)}"/>
        <body name="right_forearm" pos="0 0 {_f(-ua)}">
          <joint name="right_elbow" axis="1 0 0" range="{_range(0, 145, p.rom_scale)}" damping="1.2"/>
          <geom type="capsule" fromto="0 0 0 0 0 {_f(-fa)}" size="{_f(limb_radius * 0.88)}" density="{_f(body_density * 0.62)}"/>
          <body name="right_hand" pos="0 0 {_f(-fa)}">
            <geom type="sphere" size="0.055" density="{_f(body_density * 0.45)}"/>
            <site name="right_hand_site" pos="0 0 -0.04" size="0.024" rgba="0.20 0.50 0.92 0.9" type="sphere"/>
            <site name="right_grasp_site" pos="0 0 -0.04" size="0.024" rgba="0.20 0.50 0.92 0.9" type="sphere"/>
          </body>
        </body>
      </body>

      <body name="left_thigh" pos="{_f(-hip_x)} 0 {_f(-torso_half * 0.82)}">
        <joint name="left_hip_pitch" axis="1 0 0" range="{_range(-105, 120, p.rom_scale)}" damping="2"/>
        <joint name="left_hip_roll" axis="0 1 0" range="{_range(-55, 55, p.rom_scale)}" damping="2"/>
        <geom type="capsule" fromto="0 0 0 0 0 {_f(-th)}" size="{_f(limb_radius * 1.05)}" density="{_f(body_density * 0.88)}"/>
        <body name="left_shin" pos="0 0 {_f(-th)}">
          <joint name="left_knee" axis="1 0 0" range="{_range(0, 150, p.rom_scale)}" damping="1.5"/>
          <geom type="capsule" fromto="0 0 0 0 0 {_f(-sh)}" size="{_f(limb_radius * 0.92)}" density="{_f(body_density * 0.78)}"/>
          <body name="left_foot" pos="0 -0.04 {_f(-sh)}">
            <geom type="box" size="0.07 0.12 0.035" density="{_f(body_density * 0.48)}"/>
            <site name="left_foot_site" pos="0 -0.10 -0.02" size="0.024" rgba="0.92 0.58 0.12 0.9" type="sphere"/>
          </body>
        </body>
      </body>

      <body name="right_thigh" pos="{_f(hip_x)} 0 {_f(-torso_half * 0.82)}">
        <joint name="right_hip_pitch" axis="1 0 0" range="{_range(-105, 120, p.rom_scale)}" damping="2"/>
        <joint name="right_hip_roll" axis="0 1 0" range="{_range(-55, 55, p.rom_scale)}" damping="2"/>
        <geom type="capsule" fromto="0 0 0 0 0 {_f(-th)}" size="{_f(limb_radius * 1.05)}" density="{_f(body_density * 0.88)}"/>
        <body name="right_shin" pos="0 0 {_f(-th)}">
          <joint name="right_knee" axis="1 0 0" range="{_range(0, 150, p.rom_scale)}" damping="1.5"/>
          <geom type="capsule" fromto="0 0 0 0 0 {_f(-sh)}" size="{_f(limb_radius * 0.92)}" density="{_f(body_density * 0.78)}"/>
          <body name="right_foot" pos="0 -0.04 {_f(-sh)}">
            <geom type="box" size="0.07 0.12 0.035" density="{_f(body_density * 0.48)}"/>
            <site name="right_foot_site" pos="0 -0.10 -0.02" size="0.024" rgba="0.18 0.82 0.38 0.9" type="sphere"/>
          </body>
        </body>
      </body>
      </body>
    </body>
    '''

    actuator_joints = [
        ("torso_pitch", torso_strength), ("torso_roll", torso_strength),
        ("left_shoulder_pitch", strength), ("left_shoulder_roll", strength),
        ("right_shoulder_pitch", strength), ("right_shoulder_roll", strength),
        ("left_elbow", strength * 0.75), ("right_elbow", strength * 0.75),
        ("left_hip_pitch", strength * 1.2), ("left_hip_roll", strength),
        ("right_hip_pitch", strength * 1.2), ("right_hip_roll", strength),
        ("left_knee", strength * 1.1), ("right_knee", strength * 1.1),
    ]
    actuators = "\n".join(
        f'<motor name="act_{j}" joint="{j}" ctrllimited="true" ctrlrange="-1 1" gear="{_f(g)}"/>'
        for j, g in actuator_joints
    )

    equality_xml = []
    for region in scene.contact_regions:
        if Affordance.GRASP not in region.affordances:
            continue
        for limb in (Limb.LEFT_HAND, Limb.RIGHT_HAND):
            site_name = END_EFFECTOR_SITES[limb]
            eq_name = get_grasp_equality_name(limb, region.id)
            equality_xml.append(
                f'<connect name="{escape(eq_name)}" site1="{site_name}" site2="site_{escape(region.id)}" active="false"/>'
            )

    contact_excludes_xml = []
    for region in scene.contact_regions:
        if region.source_type == SourceType.WALL:
            continue
        for b in ("left_hand", "left_forearm", "right_hand", "right_forearm"):
            contact_excludes_xml.append(
                f'<exclude body1="{b}" body2="contact_{escape(region.id)}"/>'
            )

    xml = f'''<mujoco model="boulder_prototype_v1_{escape(profile.name)}">
  <compiler angle="degree" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <default>
    <joint limited="true" armature="0.01"/>
    <geom contype="1" conaffinity="1" solref="0.01 1"/>
  </default>
  <worldbody>
    <geom name="floor" type="plane" size="3 3 0.1" friction="1.0 0.05 0.005"/>
    {''.join(wall_xml)}
    {''.join(contact_xml)}
    {character_xml}
  </worldbody>
  <actuator>
    {actuators}
  </actuator>
  <equality>
    {''.join(equality_xml)}
  </equality>
  <contact>
    {''.join(contact_excludes_xml)}
  </contact>
</mujoco>
'''
    return xml
