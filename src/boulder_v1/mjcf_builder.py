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
    return f"{v:.4f}".rstrip("0").rstrip(".")


def _range(lo: float, hi: float, scale: float = 1.0) -> str:
    r_lo = lo * scale if lo < 0 else lo / scale
    r_hi = hi * scale if hi > 0 else hi / scale
    return f"{_f(r_lo)} {_f(r_hi)}"


def build_mjcf(scene: BoulderScene, profile: ClimberProfile) -> str:
    """Generate an anthropomorphic 25-DoF humanoid MJCF for Prototype v1.4.

    Features 25 actuated degrees of freedom across physiological joint groups:
      - Torso / Spine: 3 DoF (waist yaw, pitch, roll)
      - Arms: 5 DoF x 2 (shoulder pitch, roll, yaw; elbow pitch; wrist pitch)
      - Legs: 6 DoF x 2 (hip pitch, roll, yaw; knee pitch; ankle pitch, roll)
    """
    p = profile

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

    # Anthropometric dimensions derived from ClimberProfile
    shoulder_x = p.shoulder_width / 2.0
    hip_x = p.hip_width / 2.0
    ua, fa = p.upper_arm_length, p.forearm_length
    th, sh = p.thigh_length, p.shin_length
    m_scale = p.mass_scale
    s_scale = p.strength_scale
    rom = p.rom_scale

    # Torso split: pelvis, abdomen, chest based on p.torso_length (default 0.55)
    torso_scale = p.torso_length / 0.55
    pelvis_h = 0.14 * torso_scale
    abdomen_h = 0.16 * torso_scale
    chest_h = 0.25 * torso_scale

    # 25-DoF Humanoid Character XML
    character_xml = f'''
    <body name="climber_root" pos="0 -0.46 1.25">
      <freejoint name="root"/>
      <inertial pos="0 0 0" mass="{_f(1.0 * m_scale)}" diaginertia="{_f(0.01 * m_scale)} {_f(0.01 * m_scale)} {_f(0.01 * m_scale)}"/>
      <body name="pelvis" pos="0 0 0">
        <inertial pos="0 0 0" mass="{_f(9.0 * m_scale)}" diaginertia="{_f(0.051 * m_scale)} {_f(0.076 * m_scale)} {_f(0.097 * m_scale)}"/>
        <!-- Anatomical athletic pelvis -->
        <geom name="pelvis_geom" type="ellipsoid" size="{_f(hip_x * 0.90)} 0.095 {_f(pelvis_h * 0.48)}" pos="0 0 0" mass="{_f(9.0 * m_scale)}" rgba="0.22 0.35 0.55 1"/>
        <geom name="pelvis_hip_l" type="sphere" size="0.052" pos="{_f(-hip_x * 0.85)} 0 -0.02" rgba="0.22 0.35 0.55 1"/>
        <geom name="pelvis_hip_r" type="sphere" size="0.052" pos="{_f(hip_x * 0.85)} 0 -0.02" rgba="0.22 0.35 0.55 1"/>
        <!-- Continuous visual waist bridge connecting pelvis seamlessly upward -->
        <geom name="pelvis_waist_bridge" type="capsule" fromto="0 -0.008 0 0 -0.008 {_f(pelvis_h * 0.52)}" size="{_f(hip_x * 0.78)}" contype="0" conaffinity="0" mass="0" rgba="0.22 0.35 0.55 1"/>

        <!-- Spine / Torso chain -->
        <body name="abdomen" pos="0 0 {_f(pelvis_h * 0.5 + abdomen_h * 0.45)}">
          <inertial pos="0 0 0" mass="{_f(12.0 * m_scale)}" diaginertia="{_f(0.10 * m_scale)} {_f(0.10 * m_scale)} {_f(0.06 * m_scale)}"/>
          <joint name="waist_yaw" type="hinge" axis="0 0 1" range="{_range(-35, 35, rom)}" damping="4"/>
          <joint name="waist_pitch" type="hinge" axis="1 0 0" range="{_range(-25, 45, rom)}" damping="4"/>
          <joint name="waist_roll" type="hinge" axis="0 1 0" range="{_range(-25, 25, rom)}" damping="4"/>
          <!-- Seamless athletic waist connecting pelvis to chest -->
          <geom name="abdomen_geom" type="ellipsoid" size="{_f(hip_x * 0.82)} 0.088 {_f(abdomen_h * 0.48)}" pos="0 0 0" mass="{_f(12.0 * m_scale)}" rgba="0.28 0.48 0.72 1"/>
          <!-- Overlapping continuous abdominal core eliminating gaps -->
          <geom name="abdomen_bridge" type="capsule" fromto="0 -0.005 {_f(-abdomen_h * 0.48)} 0 -0.005 {_f(abdomen_h * 0.48)}" size="{_f(hip_x * 0.76)}" contype="0" conaffinity="0" mass="0" rgba="0.28 0.48 0.72 1"/>

          <body name="chest" pos="0 0 {_f(abdomen_h * 0.5 + chest_h * 0.45)}">
            <inertial pos="0 0 0" mass="{_f(18.0 * m_scale)}" diaginertia="{_f(0.355 * m_scale)} {_f(0.355 * m_scale)} {_f(0.140 * m_scale)}"/>
            <!-- Broad athletic V-tapered ribcage -->
            <geom name="chest_geom" type="ellipsoid" size="{_f(shoulder_x * 0.88)} 0.115 {_f(chest_h * 0.48)}" pos="0 0 0" mass="{_f(18.0 * m_scale)}" rgba="0.32 0.52 0.78 1"/>
            <!-- Lower chest visual bridge overlapping into abdomen -->
            <geom name="chest_bridge" type="capsule" fromto="0 -0.005 {_f(-chest_h * 0.45)} 0 -0.005 {_f(chest_h * 0.28)}" size="{_f(shoulder_x * 0.76)}" contype="0" conaffinity="0" mass="0" rgba="0.32 0.52 0.78 1"/>
            <!-- Continuous shoulder girdle / clavicle spanning across upper chest -->
            <geom name="shoulder_girdle" type="capsule" fromto="{_f(-shoulder_x)} 0 {_f(chest_h * 0.32)} {_f(shoulder_x)} 0 {_f(chest_h * 0.32)}" size="0.046" contype="0" conaffinity="0" mass="0" rgba="0.32 0.52 0.78 1"/>
            <geom name="deltoid_l" type="sphere" size="0.052" pos="{_f(-shoulder_x)} 0 {_f(chest_h * 0.32)}" rgba="0.32 0.52 0.78 1"/>
            <geom name="deltoid_r" type="sphere" size="0.052" pos="{_f(shoulder_x)} 0 {_f(chest_h * 0.32)}" rgba="0.32 0.52 0.78 1"/>

            <!-- Neck and Head -->
            <body name="head" pos="0 0 {_f(chest_h * 0.52)}">
              <!-- Visual trapezius slope / neck base -->
              <geom name="neck_base" type="capsule" fromto="0 -0.008 -0.015 0 -0.008 0.040" size="0.036" contype="0" conaffinity="0" mass="0" rgba="0.87 0.72 0.60 1"/>
              <geom name="neck_geom" type="capsule" fromto="0 0 0 0 0 0.055" size="0.036" mass="{_f(1.5 * m_scale)}" rgba="0.87 0.72 0.60 1"/>
              <geom name="head_geom" type="ellipsoid" pos="0 0.01 0.135" size="0.075 0.092 0.105" mass="{_f(3.5 * m_scale)}" rgba="0.87 0.72 0.60 1"/>
            </body>

            <!-- Left Arm -->
            <body name="left_upper_arm" pos="{_f(-shoulder_x)} 0 {_f(chest_h * 0.32)}">
              <joint name="left_shoulder_pitch" type="hinge" axis="1 0 0" range="{_range(-120, 160, rom)}" damping="2"/>
              <joint name="left_shoulder_roll" type="hinge" axis="0 1 0" range="{_range(-95, 120, rom)}" damping="2"/>
              <joint name="left_shoulder_yaw" type="hinge" axis="0 0 1" range="{_range(-80, 80, rom)}" damping="2"/>
              <!-- Shoulder joint cap overlapping into torso -->
              <geom name="left_shoulder_cap" type="sphere" size="0.046" pos="0 0 0" contype="0" conaffinity="0" mass="0" rgba="0.87 0.72 0.60 1"/>
              <geom name="left_upper_arm_geom" type="capsule" fromto="0 0 0 0 0 {_f(-ua)}" size="0.038" mass="{_f(2.4 * m_scale)}" rgba="0.87 0.72 0.60 1"/>

              <body name="left_forearm" pos="0 0 {_f(-ua)}">
                <joint name="left_elbow" type="hinge" axis="1 0 0" range="{_range(0, 145, rom)}" damping="1.5"/>
                <!-- Elbow joint cap -->
                <geom name="left_elbow_cap" type="sphere" size="0.035" pos="0 0 0" contype="0" conaffinity="0" mass="0" rgba="0.87 0.72 0.60 1"/>
                <geom name="left_forearm_geom" type="capsule" fromto="0 0 0 0 0 {_f(-fa)}" size="0.031" mass="{_f(1.5 * m_scale)}" rgba="0.87 0.72 0.60 1"/>

                <body name="left_hand" pos="0 0 {_f(-fa)}">
                  <joint name="left_wrist" type="hinge" axis="1 0 0" range="{_range(-60, 60, rom)}" damping="1.0"/>
                  <!-- Wrist cap & anatomical hand -->
                  <geom name="left_wrist_cap" type="sphere" size="0.026" pos="0 0 0" contype="0" conaffinity="0" mass="0" rgba="0.87 0.72 0.60 1"/>
                  <geom name="left_hand_geom" type="box" size="0.026 0.038 0.016" pos="0 0 -0.03" mass="{_f(0.55 * m_scale)}" rgba="0.87 0.72 0.60 1"/>
                  <geom name="left_fingers_geom" type="box" size="0.022 0.032 0.010" pos="0 0.008 -0.048" contype="0" conaffinity="0" mass="0" rgba="0.87 0.72 0.60 1"/>
                  <site name="left_hand_site" pos="0 0 -0.04" size="0.024" rgba="0.92 0.22 0.20 0.9" type="sphere"/>
                  <site name="left_grasp_site" pos="0 0 -0.04" size="0.024" rgba="0.92 0.22 0.20 0.9" type="sphere"/>
                </body>
              </body>
            </body>

            <!-- Right Arm -->
            <body name="right_upper_arm" pos="{_f(shoulder_x)} 0 {_f(chest_h * 0.32)}">
              <joint name="right_shoulder_pitch" type="hinge" axis="1 0 0" range="{_range(-120, 160, rom)}" damping="2"/>
              <joint name="right_shoulder_roll" type="hinge" axis="0 1 0" range="{_range(-120, 95, rom)}" damping="2"/>
              <joint name="right_shoulder_yaw" type="hinge" axis="0 0 1" range="{_range(-80, 80, rom)}" damping="2"/>
              <!-- Shoulder joint cap overlapping into torso -->
              <geom name="right_shoulder_cap" type="sphere" size="0.046" pos="0 0 0" contype="0" conaffinity="0" mass="0" rgba="0.87 0.72 0.60 1"/>
              <geom name="right_upper_arm_geom" type="capsule" fromto="0 0 0 0 0 {_f(-ua)}" size="0.038" mass="{_f(2.4 * m_scale)}" rgba="0.87 0.72 0.60 1"/>

              <body name="right_forearm" pos="0 0 {_f(-ua)}">
                <joint name="right_elbow" type="hinge" axis="1 0 0" range="{_range(0, 145, rom)}" damping="1.5"/>
                <!-- Elbow joint cap -->
                <geom name="right_elbow_cap" type="sphere" size="0.035" pos="0 0 0" contype="0" conaffinity="0" mass="0" rgba="0.87 0.72 0.60 1"/>
                <geom name="right_forearm_geom" type="capsule" fromto="0 0 0 0 0 {_f(-fa)}" size="0.031" mass="{_f(1.5 * m_scale)}" rgba="0.87 0.72 0.60 1"/>

                <body name="right_hand" pos="0 0 {_f(-fa)}">
                  <joint name="right_wrist" type="hinge" axis="1 0 0" range="{_range(-60, 60, rom)}" damping="1.0"/>
                  <!-- Wrist cap & anatomical hand -->
                  <geom name="right_wrist_cap" type="sphere" size="0.026" pos="0 0 0" contype="0" conaffinity="0" mass="0" rgba="0.87 0.72 0.60 1"/>
                  <geom name="right_hand_geom" type="box" size="0.026 0.038 0.016" pos="0 0 -0.03" mass="{_f(0.55 * m_scale)}" rgba="0.87 0.72 0.60 1"/>
                  <geom name="right_fingers_geom" type="box" size="0.022 0.032 0.010" pos="0 0.008 -0.048" contype="0" conaffinity="0" mass="0" rgba="0.87 0.72 0.60 1"/>
                  <site name="right_hand_site" pos="0 0 -0.04" size="0.024" rgba="0.20 0.50 0.92 0.9" type="sphere"/>
                  <site name="right_grasp_site" pos="0 0 -0.04" size="0.024" rgba="0.20 0.50 0.92 0.9" type="sphere"/>
                </body>
              </body>
            </body>
          </body>
        </body>

        <!-- Left Leg -->
        <body name="left_thigh" pos="{_f(-hip_x * 0.85)} 0 {_f(-pelvis_h * 0.35)}">
          <joint name="left_hip_pitch" type="hinge" axis="1 0 0" range="{_range(-110, 120, rom)}" damping="3"/>
          <joint name="left_hip_roll" type="hinge" axis="0 1 0" range="{_range(-50, 60, rom)}" damping="3"/>
          <joint name="left_hip_yaw" type="hinge" axis="0 0 1" range="{_range(-45, 45, rom)}" damping="3"/>
          <!-- Hip cap & thigh -->
          <geom name="left_hip_cap" type="sphere" size="0.052" pos="0 0 0" contype="0" conaffinity="0" mass="0" rgba="0.22 0.35 0.55 1"/>
          <geom name="left_thigh_geom" type="capsule" fromto="0 0 0 0 0 {_f(-th)}" size="0.052" mass="{_f(7.5 * m_scale)}" rgba="0.22 0.35 0.55 1"/>

          <body name="left_shin" pos="0 0 {_f(-th)}">
            <joint name="left_knee" type="hinge" axis="-1 0 0" range="{_range(0, 150, rom)}" damping="2.5"/>
            <!-- Knee joint cap -->
            <geom name="left_knee_cap" type="sphere" size="0.044" pos="0 0.008 0" contype="0" conaffinity="0" mass="0" rgba="0.87 0.72 0.60 1"/>
            <geom name="left_shin_geom" type="capsule" fromto="0 0 0 0 0 {_f(-sh)}" size="0.038" mass="{_f(3.5 * m_scale)}" rgba="0.87 0.72 0.60 1"/>

            <body name="left_foot" pos="0 0.02 {_f(-sh)}">
              <joint name="left_ankle_pitch" type="hinge" axis="1 0 0" range="{_range(-45, 35, rom)}" damping="2.0"/>
              <joint name="left_ankle_roll" type="hinge" axis="0 1 0" range="{_range(-25, 25, rom)}" damping="2.0"/>
              <!-- Sleek climbing shoe: Dark high-friction sticky rubber sole contacting holds -->
              <geom name="left_foot_geom" type="box" size="0.040 0.095 0.018" pos="0 0.035 -0.018" mass="{_f(1.2 * m_scale)}" friction="1.8 0.05 0.005" rgba="0.12 0.12 0.14 1"/>
              <!-- Shoe upper (visual): vibrant climbing shoe body -->
              <geom name="left_shoe_upper" type="box" size="0.038 0.090 0.014" pos="0 0.035 0.004" contype="0" conaffinity="0" mass="0" rgba="0.95 0.40 0.10 1"/>
              <geom name="left_shoe_heel" type="capsule" fromto="0 -0.02 0.006 0 0.02 0.006" size="0.028" contype="0" conaffinity="0" mass="0" rgba="0.18 0.18 0.20 1"/>
              <site name="left_foot_site" pos="0 0.09 -0.025" size="0.024" rgba="0.92 0.58 0.12 0.9" type="sphere"/>
            </body>
          </body>
        </body>

        <!-- Right Leg -->
        <body name="right_thigh" pos="{_f(hip_x * 0.85)} 0 {_f(-pelvis_h * 0.35)}">
          <joint name="right_hip_pitch" type="hinge" axis="1 0 0" range="{_range(-110, 120, rom)}" damping="3"/>
          <joint name="right_hip_roll" type="hinge" axis="0 1 0" range="{_range(-60, 50, rom)}" damping="3"/>
          <joint name="right_hip_yaw" type="hinge" axis="0 0 1" range="{_range(-45, 45, rom)}" damping="3"/>
          <!-- Hip cap & thigh -->
          <geom name="right_hip_cap" type="sphere" size="0.052" pos="0 0 0" contype="0" conaffinity="0" mass="0" rgba="0.22 0.35 0.55 1"/>
          <geom name="right_thigh_geom" type="capsule" fromto="0 0 0 0 0 {_f(-th)}" size="0.052" mass="{_f(7.5 * m_scale)}" rgba="0.22 0.35 0.55 1"/>

          <body name="right_shin" pos="0 0 {_f(-th)}">
            <joint name="right_knee" type="hinge" axis="-1 0 0" range="{_range(0, 150, rom)}" damping="2.5"/>
            <!-- Knee joint cap -->
            <geom name="right_knee_cap" type="sphere" size="0.044" pos="0 0.008 0" contype="0" conaffinity="0" mass="0" rgba="0.87 0.72 0.60 1"/>
            <geom name="right_shin_geom" type="capsule" fromto="0 0 0 0 0 {_f(-sh)}" size="0.038" mass="{_f(3.5 * m_scale)}" rgba="0.87 0.72 0.60 1"/>

            <body name="right_foot" pos="0 0.02 {_f(-sh)}">
              <joint name="right_ankle_pitch" type="hinge" axis="1 0 0" range="{_range(-45, 35, rom)}" damping="2.0"/>
              <joint name="right_ankle_roll" type="hinge" axis="0 1 0" range="{_range(-25, 25, rom)}" damping="2.0"/>
              <!-- Sleek climbing shoe: Dark high-friction sticky rubber sole contacting holds -->
              <geom name="right_foot_geom" type="box" size="0.040 0.095 0.018" pos="0 0.035 -0.018" mass="{_f(1.2 * m_scale)}" friction="1.8 0.05 0.005" rgba="0.12 0.12 0.14 1"/>
              <!-- Shoe upper (visual): vibrant climbing shoe body -->
              <geom name="right_shoe_upper" type="box" size="0.038 0.090 0.014" pos="0 0.035 0.004" contype="0" conaffinity="0" mass="0" rgba="0.95 0.40 0.10 1"/>
              <geom name="right_shoe_heel" type="capsule" fromto="0 -0.02 0.006 0 0.02 0.006" size="0.028" contype="0" conaffinity="0" mass="0" rgba="0.18 0.18 0.20 1"/>
              <site name="right_foot_site" pos="0 0.09 -0.025" size="0.024" rgba="0.18 0.82 0.38 0.9" type="sphere"/>
            </body>
          </body>
        </body>
      </body>
    </body>
    '''

    # Actuators: 25 motors scaled by p.strength_scale
    actuator_specs = [
        # Torso / Waist (3)
        ("waist_yaw", 90.0), ("waist_pitch", 110.0), ("waist_roll", 90.0),
        # Arms (5x2 = 10)
        ("left_shoulder_pitch", 85.0), ("left_shoulder_roll", 85.0), ("left_shoulder_yaw", 75.0),
        ("left_elbow", 65.0), ("left_wrist", 35.0),
        ("right_shoulder_pitch", 85.0), ("right_shoulder_roll", 85.0), ("right_shoulder_yaw", 75.0),
        ("right_elbow", 65.0), ("right_wrist", 35.0),
        # Legs (6x2 = 12)
        ("left_hip_pitch", 140.0), ("left_hip_roll", 110.0), ("left_hip_yaw", 80.0),
        ("left_knee", 130.0), ("left_ankle_pitch", 55.0), ("left_ankle_roll", 40.0),
        ("right_hip_pitch", 140.0), ("right_hip_roll", 110.0), ("right_hip_yaw", 80.0),
        ("right_knee", 130.0), ("right_ankle_pitch", 55.0), ("right_ankle_roll", 40.0),
    ]

    actuators = "\n".join(
        f'<motor name="act_{name}" joint="{name}" ctrllimited="true" ctrlrange="-1 1" gear="{_f(g * s_scale)}"/>'
        for name, g in actuator_specs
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
    # Hold exclusions with hands, forearms, and shins
    for region in scene.contact_regions:
        if region.source_type == SourceType.WALL:
            continue
        for b in ("left_hand", "left_forearm", "right_hand", "right_forearm", "left_shin", "right_shin"):
            contact_excludes_xml.append(
                f'<exclude body1="{b}" body2="contact_{escape(region.id)}"/>'
            )
    # Wall exclusions with hands
    for wall in scene.walls:
        for b in ("left_hand", "right_hand"):
            contact_excludes_xml.append(f'<exclude body1="{b}" body2="{escape(wall.id)}"/>')
    # Self-collision exclusions for adjacent torso/head/limb segments
    self_excludes = [
        ("pelvis", "abdomen"),
        ("abdomen", "chest"),
        ("chest", "head"),
        ("pelvis", "left_thigh"),
        ("pelvis", "right_thigh"),
        ("chest", "left_upper_arm"),
        ("chest", "right_upper_arm"),
        ("left_thigh", "left_shin"),
        ("right_thigh", "right_shin"),
        ("left_shin", "left_foot"),
        ("right_shin", "right_foot"),
        ("left_upper_arm", "left_forearm"),
        ("right_upper_arm", "right_forearm"),
        ("left_forearm", "left_hand"),
        ("right_forearm", "right_hand"),
    ]
    for b1, b2 in self_excludes:
        contact_excludes_xml.append(f'<exclude body1="{b1}" body2="{b2}"/>')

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
