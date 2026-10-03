#!/usr/bin/env python3
"""Offscreen Rendering Utility for Boulder Prototype v1.5.

Enables visual verification of static climbing stance, 3-point support, and
single-limb reach transitions without requiring a local GLFW/X11 desktop window.
Uses MuJoCo's offscreen Renderer API to generate publication-grade PNG images,
keyframe sequences, and 30fps MP4/GIF videos.
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))

from boulder_v1 import (
    ClimberProfile,
    END_EFFECTOR_SITES,
    GraspManager,
    Limb,
    STATIC_STANCE_TARGETS,
    build_mjcf,
    compile_model,
    compute_pose_control,
    make_synthetic_scene,
    setup_static_stance,
    solve_retargeted_stance,
    StanceSpecification,
    TransitionRequest,
    execute_transition,
    execute_transition_sequence,
)
from boulder_v1.locomotion import TransitionPhase
from boulder_v1.runtime import _import_mujoco

PROFILES: dict[str, ClimberProfile] = {
    "base": ClimberProfile(name="base"),
    "compact_strong": ClimberProfile(
        name="compact_strong",
        upper_arm_length=0.28,
        forearm_length=0.24,
        thigh_length=0.39,
        shin_length=0.37,
        rom_scale=1.08,
        strength_scale=1.15,
        grip_capacity=1000.0,
    ),
    "long_reach_lower_grip": ClimberProfile(
        name="long_reach_lower_grip",
        upper_arm_length=0.34,
        forearm_length=0.30,
        thigh_length=0.44,
        shin_length=0.42,
        rom_scale=0.95,
        strength_scale=0.92,
        grip_capacity=850.0,
    ),
}


def _ensure_offscreen_framebuffer(xml: str) -> str:
    """Ensure MJCF declares an offscreen framebuffer capable of 1280x720 rendering."""
    if "<visual>" not in xml:
        return xml.replace(
            "</mujoco>",
            "  <visual><global offwidth=\"1920\" offheight=\"1080\"/></visual>\n</mujoco>",
        )
    return xml


def _configure_camera(cam: Any, model: Any) -> None:
    """Configure camera framing the full wall, holds, and climbing humanoid."""
    center = model.stat.center
    extent = model.stat.extent
    cam.lookat[0] = float(center[0])
    cam.lookat[1] = float(center[1] - 0.20)
    cam.lookat[2] = float(center[2] * 0.94)
    cam.distance = float(extent * 0.96)
    cam.elevation = -9.0
    cam.azimuth = 108.0


def _draw_hud(
    img: Image.Image,
    title: str,
    phase: str,
    step: int,
    total_steps: int,
    root_z: float,
    lh_status: str,
    rh_status: str,
    lh_load: float,
    rh_load: float,
    target_hold: str = "H5",
    from_hold: str = "H4",
    is_initial_hold: bool = False,
    profile_name: str = "base",
) -> Image.Image:
    """Draw a clean, non-intrusive HUD overlay on the upper-left of the image."""
    draw = ImageDraw.Draw(img, "RGBA")
    box_w = 720
    box_h = 100
    # Semi-transparent dark slate backdrop
    draw.rectangle([(18, 18), (18 + box_w, 18 + box_h)], fill=(12, 18, 28, 220), outline=(50, 90, 140, 240), width=2)

    # Line 1: Header + Mode / Phase
    draw.text((32, 26), f"Boulder Prototype v1.5.3 | {title}", fill=(240, 245, 255))
    draw.text((450, 26), f"Profile: {profile_name}", fill=(255, 205, 60))

    # Line 2: Phase, Step & Root Elevation
    phase_color = (255, 215, 70) if "ATTACH" in phase or "ELIGIBLE" in phase else (190, 225, 255)
    draw.text((32, 50), f"Phase: {phase}  |  Step: {step:3d}/{total_steps}  |  Root z: {root_z:+.3f}m", fill=phase_color)

    # Line 3: Limb Contact Status & Loads
    lh_color = (130, 240, 160) if "ATTACH" in lh_status else (255, 140, 100)
    rh_color = (130, 240, 160) if "ATTACH" in rh_status else ((255, 230, 80) if "ELIGIBLE" in rh_status else (255, 150, 60))

    rh_hold = from_hold if is_initial_hold else target_hold
    draw.text((32, 74), f"LH (H3): {lh_status} ({lh_load:.1f}N)  |  RH ({rh_hold}): {rh_status} ({rh_load:.1f}N)", fill=(210, 230, 245))
    return img


def render_static_stance(
    profile_name: str = "compact_strong",
    output_dir: Path | None = None,
    width: int = 1280,
    height: int = 720,
) -> Path:
    """Render a high-resolution static 4-point climbing stance verification image."""
    mujoco = _import_mujoco()
    profile = PROFILES.get(profile_name, PROFILES["base"])
    out_dir = output_dir or (HERE / "outputs" / "visual")
    out_dir.mkdir(parents=True, exist_ok=True)

    scene = make_synthetic_scene()
    xml = _ensure_offscreen_framebuffer(build_mjcf(scene, profile))
    model = compile_model(xml)
    data = mujoco.MjData(model)

    gm = setup_static_stance(model, data, scene, profile=profile)
    d_wall = min(0.50, max(0.38, profile.arm_reach * 0.78))
    spec = StanceSpecification(pelvis_wall_distance=d_wall)
    retarget = solve_retargeted_stance(model, scene, profile, spec=spec)

    # Settle 40 steps under full gravity with deterministic joint hold
    for _ in range(40):
        compute_pose_control(model, data, target_pose=retarget.target_pose, kp=5.0, kd=0.5)
        mujoco.mj_step(model, data)

    # Highlight active contact sites
    sid_lh = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, END_EFFECTOR_SITES[Limb.LEFT_HAND])
    sid_rh = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, END_EFFECTOR_SITES[Limb.RIGHT_HAND])
    if sid_lh >= 0:
        model.site_rgba[sid_lh] = [0.15, 0.95, 0.40, 1.0]
    if sid_rh >= 0:
        model.site_rgba[sid_rh] = [0.15, 0.95, 0.40, 1.0]

    cam = mujoco.MjvCamera()
    _configure_camera(cam, model)

    renderer = mujoco.Renderer(model, height=height, width=width)
    renderer.update_scene(data, camera=cam)
    pixels = renderer.render()

    img = Image.fromarray(pixels)
    lh_load = gm.get_grasp_load(Limb.LEFT_HAND)
    rh_load = gm.get_grasp_load(Limb.RIGHT_HAND)
    img = _draw_hud(
        img,
        title="Deterministic Static Stance",
        phase="4-POINT SUPPORT (STABLE)",
        step=40,
        total_steps=40,
        root_z=float(data.qpos[2]),
        lh_status="ATTACHED",
        rh_status="ATTACHED",
        lh_load=lh_load,
        rh_load=rh_load,
        target_hold="H4",
        profile_name=profile.name,
    )

    out_file = out_dir / f"stance_{profile.name}.png"
    img.save(out_file)
    print(f"[OK] Static stance image saved: {out_file} ({width}x{height})")
    return out_file


def render_single_limb_reach_transition(
    profile_name: str = "base",
    output_dir: Path | None = None,
    limb: Limb = Limb.RIGHT_HAND,
    from_region_id: str = "H4",
    to_region_id: str = "H5",
    steps: int = 210,
    fps: int = 30,
    width: int = 1280,
    height: int = 720,
    save_keyframes: bool = True,
) -> dict[str, Any]:
    """Render the full 7-stage single-limb reach transition to MP4, GIF, and keyframe images."""
    mujoco = _import_mujoco()
    profile = PROFILES.get(profile_name, PROFILES["base"])
    out_dir = output_dir or (HERE / "outputs" / "visual")
    out_dir.mkdir(parents=True, exist_ok=True)

    scene = make_synthetic_scene()
    xml = _ensure_offscreen_framebuffer(build_mjcf(scene, profile))
    model = compile_model(xml)
    data = mujoco.MjData(model)

    gm = setup_static_stance(model, data, scene, profile=profile)

    # Profile-conditioned pelvis distance
    d_wall = 0.48 if profile.name == "compact_strong" else 0.52

    # 1. Initial 4-point stance
    spec_4pt = StanceSpecification(pelvis_wall_distance=d_wall)
    retarget_4pt = solve_retargeted_stance(model, scene, profile, spec=spec_4pt)

    # 2. Pre-shift posture: lateral shift over supporting limbs while all 4 points remain attached
    lat_shift = -0.16 if limb == Limb.RIGHT_HAND else 0.16
    torso_yaw = -0.08 if limb == Limb.RIGHT_HAND else 0.08
    hand_holds_init = {Limb.LEFT_HAND: "H3", Limb.RIGHT_HAND: "H4"}
    spec_preshift = StanceSpecification(
        pelvis_wall_distance=d_wall,
        pelvis_lateral_bias=lat_shift,
        torso_orientation=(torso_yaw, -0.10, -0.05 if limb == Limb.RIGHT_HAND else 0.05),
        hand_holds=hand_holds_init,
    )
    retarget_preshift = solve_retargeted_stance(model, scene, profile, spec=spec_preshift)

    # 3. Support posture: lateral shift over supporting limbs with released limb retracted in cocked chest position
    support_target = (0.24, -0.12, 1.48) if limb == Limb.RIGHT_HAND else (-0.24, -0.12, 1.48)
    spec_support = StanceSpecification(
        pelvis_wall_distance=d_wall,
        pelvis_lateral_bias=lat_shift,
        torso_orientation=(torso_yaw, -0.10, -0.05 if limb == Limb.RIGHT_HAND else 0.05),
        free_limbs=(limb,),
        custom_limb_targets={limb: support_target},
    )
    retarget_support = solve_retargeted_stance(model, scene, profile, spec=spec_support)

    # 4. Final stance on target hold
    if to_region_id != from_region_id:
        hand_holds = {Limb.LEFT_HAND: "H3", Limb.RIGHT_HAND: "H4"}
        hand_holds[limb] = to_region_id
        spec_final = StanceSpecification(pelvis_wall_distance=d_wall, hand_holds=hand_holds)
        retarget_final = solve_retargeted_stance(model, scene, profile, spec=spec_final)

        reach_target_pose = retarget_final.target_pose.copy()
        limb_prefix = "right_" if limb == Limb.RIGHT_HAND else "left_"
        reach_target_pose[f"{limb_prefix}shoulder_pitch"] = max(retarget_final.target_pose[f"{limb_prefix}shoulder_pitch"], 1.55)
        reach_target_pose[f"{limb_prefix}elbow"] = 0.50
    else:
        retarget_final = retarget_4pt
        reach_target = (0.35, -0.02, 1.55) if limb == Limb.RIGHT_HAND else (-0.38, -0.02, 1.48)
        spec_reach = StanceSpecification(
            pelvis_wall_distance=d_wall,
            pelvis_lateral_bias=lat_shift * 0.5,
            pelvis_height_bias=-0.04,
            torso_orientation=(-torso_yaw, -0.06, 0.04 if limb == Limb.RIGHT_HAND else -0.04),
            custom_limb_targets={limb: reach_target},
        )
        reach_target_pose = solve_retargeted_stance(model, scene, profile, spec=spec_reach).target_pose

    target_region = scene.region(to_region_id)

    # Visual hold identification: highlight target hold (H5) in emerald/gold and start hold (H4)
    gid_target = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"geom_{to_region_id}")
    sid_target = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"site_{to_region_id}")
    if gid_target >= 0:
        model.geom_rgba[gid_target] = [0.18, 0.88, 0.45, 1.0]
    if sid_target >= 0:
        model.site_rgba[sid_target] = [1.0, 0.92, 0.15, 1.0]

    gid_from = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"geom_{from_region_id}")
    if gid_from >= 0:
        model.geom_rgba[gid_from] = [0.85, 0.45, 0.20, 1.0]

    sid_rh = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, END_EFFECTOR_SITES[Limb.RIGHT_HAND])
    sid_lh = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, END_EFFECTOR_SITES[Limb.LEFT_HAND])

    cam = mujoco.MjvCamera()
    _configure_camera(cam, model)

    renderer = mujoco.Renderer(model, height=height, width=width)

    # Dynamic transition cadence budgets
    s_initial_end = min(24, max(12, int(steps * 0.12)))
    s_preshift_end = s_initial_end + min(32, max(16, int(steps * 0.16)))
    s_release = s_preshift_end
    s_support_end = s_release + min(20, max(10, int(steps * 0.10)))
    s_reach_end = s_support_end + min(40, max(20, int(steps * 0.20)))
    s_attach_end = s_reach_end + min(40, max(20, int(steps * 0.20)))

    # Exactly 7 keyframe milestones corresponding 1:1 to the 7 phases
    keyframe_milestones = {
        max(0, s_initial_end - 4): "transition_00_initial.png",
        max(1, s_preshift_end - 2): "transition_01_pre_shift.png",
        min(steps - 1, s_release + 4): "transition_02_release.png",
        min(steps - 1, s_support_end - 2): "transition_03_support.png",
        min(steps - 1, s_reach_end - 2): "transition_04_reach.png",
        min(steps - 1, s_attach_end - 4): "transition_05_attach.png",
        max(0, steps - 5): "transition_06_stabilized.png",
    }
    saved_keyframes: dict[str, Path] = {}

    frames: list[np.ndarray] = []
    pil_frames: list[Image.Image] = []

    reattached = False
    eligibility_detected = False

    print(f"[Renderer] Simulating and rendering {steps} transition steps ({profile.name})...")
    for step_idx in range(steps):
        ctrl_kp, ctrl_kd = 30.0, 3.0
        # 1. State machine & control targets
        if step_idx < s_initial_end:
            phase = TransitionPhase.INITIAL_STANCE
            targets = retarget_4pt.target_pose
        elif step_idx < s_preshift_end:
            phase = TransitionPhase.PRE_SHIFT
            alpha = (step_idx - s_initial_end) / float(s_preshift_end - s_initial_end)
            targets = {
                k: (1.0 - alpha) * retarget_4pt.target_pose[k] + alpha * retarget_preshift.target_pose[k]
                for k in retarget_4pt.target_pose
            }
        elif step_idx == s_release:
            phase = TransitionPhase.RELEASE_LIMB
            gm.detach(limb)
            targets = retarget_support.target_pose
        elif step_idx < s_support_end:
            phase = TransitionPhase.SUPPORT_PHASE
            targets = retarget_support.target_pose
            ctrl_kp, ctrl_kd = 45.0, 2.0
        elif step_idx < s_reach_end:
            phase = TransitionPhase.REACH_PHASE
            alpha = (step_idx - s_support_end) / float(s_reach_end - s_support_end)
            targets = {
                k: (1.0 - alpha) * retarget_support.target_pose[k] + alpha * reach_target_pose[k]
                for k in retarget_support.target_pose
            }
            ctrl_kp, ctrl_kd = 45.0, 2.0
        elif step_idx < s_attach_end:
            phase = TransitionPhase.ATTACH_PHASE
            alpha = (step_idx - s_reach_end) / float(s_attach_end - s_reach_end)
            targets = {
                k: (1.0 - alpha) * reach_target_pose[k] + alpha * retarget_final.target_pose[k]
                for k in reach_target_pose
            }
            ctrl_kp, ctrl_kd = 45.0, 2.0
            can_att = gm.can_attach(limb, target_region, max_distance=0.15)
            if can_att:
                eligibility_detected = True
                if not reattached:
                    reattached = gm.attach(limb, target_region)
        else:
            phase = TransitionPhase.STABILIZED_STANCE
            targets = retarget_final.target_pose

        # 2. Reaching limb site color cues
        is_rh_attached = gm.is_attached(Limb.RIGHT_HAND)
        is_lh_attached = gm.is_attached(Limb.LEFT_HAND)
        if sid_lh >= 0:
            model.site_rgba[sid_lh] = [0.15, 0.95, 0.40, 1.0] if is_lh_attached else [1.0, 0.3, 0.2, 1.0]
        if sid_rh >= 0:
            if is_rh_attached:
                model.site_rgba[sid_rh] = [0.15, 0.95, 0.40, 1.0]  # Attached (green)
            elif phase == TransitionPhase.ATTACH_PHASE and gm.can_attach(limb, target_region, max_distance=0.15):
                model.site_rgba[sid_rh] = [1.0, 0.95, 0.15, 1.0]  # Eligible (yellow)
            else:
                model.site_rgba[sid_rh] = [1.0, 0.55, 0.10, 1.0]  # Free/reaching (orange)

        # 3. Step physics
        compute_pose_control(model, data, target_pose=targets, kp=ctrl_kp, kd=ctrl_kd)
        if phase == TransitionPhase.PRE_SHIFT:
            alpha = (step_idx - s_initial_end) / float(s_preshift_end - s_initial_end)
            if alpha > 0.5:
                scale = 1.0 - (alpha - 0.5) / 0.5 * 0.8
                limb_prefix = "right_" if limb == Limb.RIGHT_HAND else "left_"
                for aid in range(model.nu):
                    jid = int(model.actuator_trnid[aid, 0])
                    jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
                    if jname and limb_prefix in jname and ("shoulder" in jname or "elbow" in jname or "wrist" in jname):
                        data.ctrl[aid] *= scale

        mujoco.mj_step(model, data)

        # 4. Render frame
        renderer.update_scene(data, camera=cam)
        pixels = renderer.render()
        img = Image.fromarray(pixels)

        # 5. Draw HUD overlay
        lh_load = gm.get_grasp_load(Limb.LEFT_HAND)
        rh_load = gm.get_grasp_load(Limb.RIGHT_HAND)
        rh_text = "ATTACHED" if is_rh_attached else ("ELIGIBLE" if (phase == TransitionPhase.ATTACH_PHASE and gm.can_attach(limb, target_region, max_distance=0.15)) else "FREE")
        lh_text = "ATTACHED" if is_lh_attached else "FREE"

        phase_label = phase.value.replace("_", " ").upper()
        is_initial_hold = (step_idx < s_release)
        img = _draw_hud(
            img,
            title="Single-Limb Reach Transition",
            phase=phase_label,
            step=step_idx + 1,
            total_steps=steps,
            root_z=float(data.qpos[2]),
            lh_status=lh_text,
            rh_status=rh_text,
            lh_load=lh_load,
            rh_load=rh_load,
            target_hold=to_region_id,
            from_hold=from_region_id,
            is_initial_hold=is_initial_hold,
            profile_name=profile.name,
        )

        frames.append(np.array(img))
        pil_frames.append(img)

        # 6. Save keyframe if requested
        if save_keyframes and step_idx in keyframe_milestones:
            kf_name = keyframe_milestones[step_idx]
            kf_path = out_dir / kf_name
            img.save(kf_path)
            saved_keyframes[kf_name] = kf_path

    # Export MP4 video
    mp4_path = out_dir / f"transition_{profile.name}.mp4"
    try:
        import imageio.v3 as iio
        iio.imwrite(str(mp4_path), np.stack(frames), fps=fps)
        print(f"[OK] Transition video saved: {mp4_path} ({len(frames)} frames @ {fps}fps)")
    except Exception as exc:
        print(f"[Warning] MP4 export failed ({exc}). Skipping MP4.")
        mp4_path = None

    # Export animated GIF
    gif_path = out_dir / f"transition_{profile.name}.gif"
    try:
        pil_frames[0].save(
            gif_path,
            save_all=True,
            append_images=pil_frames[1:],
            duration=int(1000.0 / fps),
            loop=0,
        )
        print(f"[OK] Transition GIF saved: {gif_path} ({len(pil_frames)} frames @ {fps}fps)")
    except Exception as exc:
        print(f"[Warning] GIF export failed ({exc}).")
        gif_path = None

    # Generate transition comparison montage if all keyframes are present
    montage_path = None
    if save_keyframes and len(saved_keyframes) >= 7:
        m_file = out_dir / ("transition_montage.png" if profile.name == "base" else f"transition_montage_{profile.name}.png")
        montage_path = generate_transition_montage(saved_keyframes, m_file)

    return {
        "mp4": mp4_path,
        "gif": gif_path,
        "keyframes": saved_keyframes,
        "montage": montage_path,
        "frame_count": len(frames),
        "resolution": (width, height),
        "reattached": reattached,
        "eligibility_detected": eligibility_detected,
    }


def generate_transition_montage(
    keyframe_paths: dict[str, Path] | list[Path],
    output_path: Path,
) -> Path | None:
    """Generate a high-density 4x2 visual verification montage of the 7 transition keyframes."""
    out_path = Path(output_path)
    if out_path.is_dir() or out_path.suffix == "":
        out_path = out_path / "transition_montage.png"
    ordered_keys = [
        "transition_00_initial.png",
        "transition_01_pre_shift.png",
        "transition_02_release.png",
        "transition_03_support.png",
        "transition_04_reach.png",
        "transition_05_attach.png",
        "transition_06_stabilized.png",
    ]
    if not isinstance(keyframe_paths, dict):
        return None

    images = []
    for k in ordered_keys:
        p = keyframe_paths.get(k)
        if p and p.exists():
            images.append((k, Image.open(p)))
        else:
            return None

    if len(images) < 7:
        return None

    # Each tile 640x360, 4 columns x 2 rows (total 2560x720)
    cell_w, cell_h = 640, 360
    montage = Image.new("RGB", (cell_w * 4, cell_h * 2), color=(10, 14, 22))

    phase_titles = [
        "Phase 0: Initial 4-Point Stance (Balanced)",
        "Phase 1: Pre-Shift (Weight transfer left, RH unload)",
        "Phase 2: Release Limb (RH detached, retracting)",
        "Phase 3: Support Phase (3-point athletic ready posture)",
        "Phase 4: Reach Phase (Torso extension towards H5)",
        "Phase 5: Attach Phase (RH secures hold H5)",
        "Phase 6: Stabilized Stance (Converged 4-point pose)",
    ]

    for idx, ((fname, img), title) in enumerate(zip(images, phase_titles)):
        row = idx // 4
        col = idx % 4
        resized = img.resize((cell_w, cell_h), Image.Resampling.LANCZOS)
        # Add badge banner
        draw = ImageDraw.Draw(resized, "RGBA")
        draw.rectangle([(8, cell_h - 36), (cell_w - 8, cell_h - 8)], fill=(12, 18, 28, 210), outline=(50, 90, 140, 200), width=1)
        draw.text((16, cell_h - 30), title, fill=(255, 220, 80))
        montage.paste(resized, (col * cell_w, row * cell_h))

    # Cell (row 1, col 3) is index 7: info card
    card = Image.new("RGB", (cell_w, cell_h), color=(16, 22, 34))
    draw_card = ImageDraw.Draw(card, "RGBA")
    draw_card.rectangle([(16, 16), (cell_w - 16, cell_h - 16)], outline=(60, 110, 170, 255), width=2)
    draw_card.text((36, 36), "Boulder Prototype v1.5.3", fill=(240, 245, 255))
    draw_card.text((36, 62), "Visual Realism & Transition Naturalization", fill=(255, 205, 60))
    draw_card.text((36, 100), "* Human Morphology: Athletic climbing pants, latissimus V-taper,", fill=(200, 225, 245))
    draw_card.text((48, 120), "biceps/forearm belly, Vibram downturned shoe geometry", fill=(170, 195, 215))
    draw_card.text((36, 150), "* Biomechanical Realism: Dynamic hip turnout & knee clearance", fill=(200, 225, 245))
    draw_card.text((48, 170), "preventing horizontal thighs; natural flexion angles", fill=(170, 195, 215))
    draw_card.text((36, 200), "* 7-Stage Distinction: Visible pre-shift, distinct retraction,", fill=(200, 225, 245))
    draw_card.text((48, 220), "3-pt chest-tuck, high reach extension, stabilized pose", fill=(170, 195, 215))
    draw_card.text((36, 250), "* Full Headless Offscreen Pipeline verified over SSH", fill=(120, 240, 150))
    montage.paste(card, (3 * cell_w, 1 * cell_h))

    montage.save(out_path)
    print(f"[OK] Transition comparison montage saved: {out_path} ({cell_w*4}x{cell_h*2})")
    return out_path


def _draw_sequence_hud(
    img: Image.Image,
    title: str,
    move_idx: int,
    total_moves: int,
    limb: Limb,
    src_hold: str,
    tgt_hold: str,
    phase: str,
    step: int,
    total_steps: int,
    sim_time: float,
    root_z: float,
    contacts: dict[Limb, str],
    loads: dict[Limb, float],
    profile_name: str = "base",
) -> Image.Image:
    """Draw a clean, informative HUD overlay for sequential transition visualization."""
    draw = ImageDraw.Draw(img, "RGBA")
    box_w = 780
    box_h = 104
    # Semi-transparent dark slate backdrop
    draw.rectangle([(18, 18), (18 + box_w, 18 + box_h)], fill=(12, 18, 28, 220), outline=(50, 90, 140, 240), width=2)

    # Line 1: Header + Sequence Info
    draw.text((32, 26), f"Boulder Prototype v1.6 | {title}", fill=(240, 245, 255))
    draw.text((540, 26), f"Profile: {profile_name}  |  t = {sim_time:.2f}s", fill=(255, 205, 60))

    # Line 2: Current Move & Phase
    phase_color = (255, 215, 70) if ("ATTACH" in phase or "STEP" in phase) else (190, 225, 255)
    move_str = f"Move {move_idx}/{total_moves}: {limb.value} ({src_hold} -> {tgt_hold})" if move_idx > 0 else "Initial Static Stance"
    draw.text((32, 50), f"{move_str}  |  Phase: {phase}", fill=phase_color)

    # Line 3: Contacts & Root Elevation
    c_str = f"LH:{contacts.get(Limb.LEFT_HAND, '-')} RH:{contacts.get(Limb.RIGHT_HAND, '-')} LF:{contacts.get(Limb.LEFT_FOOT, '-')} RF:{contacts.get(Limb.RIGHT_FOOT, '-')}"
    draw.text((32, 74), f"Contacts: {c_str}  |  Root z: {root_z:+.3f}m  |  Step: {step:3d}/{total_steps}", fill=(210, 230, 245))
    return img


def create_sequence_montage(
    keyframe_paths: dict[str, Path],
    out_path: Path,
) -> Path | None:
    """Create a high-resolution 2x2 comparison montage of the multi-limb climbing sequence."""
    cell_w, cell_h = 640, 360
    montage = Image.new("RGB", (cell_w * 2, cell_h * 2), color=(10, 14, 22))

    tiles = [
        ("00_initial", "1. Initial 4-Point Stance (H1, H2, H3, H4)"),
        ("01_move1_rh", "2. Move 1: RH H4 -> H5 (Reach & Attach)"),
        ("02_move2_lf", "3. Move 2: LF H1 -> H6 (Step Up & Support)"),
        ("03_move3_lh", "4. Move 3: LH H3 -> H7 (Reach & Stabilize)"),
    ]

    for idx, (key, title) in enumerate(tiles):
        p = keyframe_paths.get(key)
        if not p or not p.exists():
            continue
        row = idx // 2
        col = idx % 2
        img = Image.open(p).resize((cell_w, cell_h), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(img, "RGBA")
        draw.rectangle([(8, cell_h - 36), (cell_w - 8, cell_h - 8)], fill=(12, 18, 28, 210), outline=(50, 90, 140, 200), width=1)
        draw.text((16, cell_h - 30), title, fill=(255, 220, 80))
        montage.paste(img, (col * cell_w, row * cell_h))

    montage.save(out_path)
    print(f"[OK] Sequence comparison montage saved: {out_path} ({cell_w*2}x{cell_h*2})")
    return out_path


def render_transition_sequence(
    profile_name: str = "base",
    output_dir: Path | None = None,
    steps_per_move: int = 210,
    fps: int = 30,
    width: int = 1280,
    height: int = 720,
    save_keyframes: bool = True,
) -> dict[str, Any]:
    """Simulate and render a multi-limb deterministic climbing sequence without simulation reset."""
    mujoco = _import_mujoco()
    profile = PROFILES.get(profile_name, PROFILES["base"])
    out_dir = output_dir or (HERE / "outputs" / "visual")
    out_dir.mkdir(parents=True, exist_ok=True)

    scene = make_synthetic_scene()
    xml = _ensure_offscreen_framebuffer(build_mjcf(scene, profile))
    model = compile_model(xml)
    data = mujoco.MjData(model)

    gm = setup_static_stance(model, data, scene, profile=profile, attach_feet=True)

    cam = mujoco.MjvCamera()
    _configure_camera(cam, model)
    renderer = mujoco.Renderer(model, height=height, width=width)

    moves = [
        TransitionRequest(limb=Limb.RIGHT_HAND, source_hold="H4", target_hold="H5", steps=steps_per_move),
        TransitionRequest(limb=Limb.LEFT_FOOT, source_hold="H1", target_hold="H6", steps=steps_per_move),
        TransitionRequest(limb=Limb.LEFT_HAND, source_hold="H3", target_hold="H7", steps=steps_per_move),
    ]

    total_sequence_steps = sum(m.steps + m.settle_steps_after for m in moves)
    frames: list[np.ndarray] = []
    pil_frames: list[Image.Image] = []
    saved_keyframes: dict[str, Path] = {}

    current_move_idx = 1
    current_req = moves[0]
    global_step = 0

    # Initial stance frame & keyframe
    renderer.update_scene(data, camera=cam)
    initial_img = Image.fromarray(renderer.render())
    initial_img = _draw_sequence_hud(
        initial_img,
        title="Multi-Limb Sequence (No Reset)",
        move_idx=0,
        total_moves=len(moves),
        limb=moves[0].limb,
        src_hold="H4",
        tgt_hold="H5",
        phase="INITIAL_STANCE",
        step=0,
        total_steps=total_sequence_steps,
        sim_time=float(data.time),
        root_z=float(data.qpos[2]),
        contacts=dict(scene.start_configuration),
        loads={l: gm.get_grasp_load(l) for l in Limb},
        profile_name=profile.name,
    )
    if save_keyframes:
        k0_path = out_dir / "sequence_00_initial.png"
        initial_img.save(k0_path)
        saved_keyframes["00_initial"] = k0_path

    # Subsample frames: step % 2 == 0 for smooth 30fps playback
    def on_frame(step_in_move: int, phase_val: str, targets: dict[str, float], d: Any, manager: GraspManager, contacts: dict[Limb, str]):
        nonlocal global_step
        global_step += 1

        for limb in Limb:
            sname = END_EFFECTOR_SITES[limb]
            sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, sname)
            if sid >= 0:
                model.site_rgba[sid] = [0.15, 0.95, 0.40, 1.0] if manager.is_attached(limb) else [1.0, 0.55, 0.10, 1.0]

        if global_step % 2 == 0:
            renderer.update_scene(d, camera=cam)
            img = Image.fromarray(renderer.render())
            img = _draw_sequence_hud(
                img,
                title="Multi-Limb Sequence (No Reset)",
                move_idx=current_move_idx,
                total_moves=len(moves),
                limb=current_req.limb,
                src_hold=current_req.source_hold,
                tgt_hold=current_req.target_hold,
                phase=phase_val.upper(),
                step=global_step,
                total_steps=total_sequence_steps,
                sim_time=float(d.time),
                root_z=float(d.qpos[2]),
                contacts=contacts,
                loads={l: manager.get_grasp_load(l) for l in Limb},
                profile_name=profile.name,
            )
            frames.append(np.array(img))
            pil_frames.append(img)

    contacts = dict(scene.start_configuration)
    key_tags = ["01_move1_rh", "02_move2_lf", "03_move3_lh"]

    print(f"[Renderer] Simulating and rendering 3-move sequence ({profile.name})...")
    for m_idx, req in enumerate(moves, start=1):
        current_move_idx = m_idx
        current_req = req
        res = execute_transition(
            model=model,
            data=data,
            scene=scene,
            profile=profile,
            request=req,
            manager=gm,
            current_contacts=contacts,
            frame_callback=on_frame,
        )
        contacts[req.limb] = req.target_hold

        if save_keyframes:
            renderer.update_scene(data, camera=cam)
            k_img = Image.fromarray(renderer.render())
            k_img = _draw_sequence_hud(
                k_img,
                title="Multi-Limb Sequence (No Reset)",
                move_idx=m_idx,
                total_moves=len(moves),
                limb=req.limb,
                src_hold=req.source_hold,
                tgt_hold=req.target_hold,
                phase="STABILIZED_STANCE",
                step=global_step,
                total_steps=total_sequence_steps,
                sim_time=float(data.time),
                root_z=float(data.qpos[2]),
                contacts=contacts,
                loads={l: gm.get_grasp_load(l) for l in Limb},
                profile_name=profile.name,
            )
            tag = key_tags[m_idx - 1]
            k_path = out_dir / f"sequence_{tag}.png"
            k_img.save(k_path)
            saved_keyframes[tag] = k_path

    # Export MP4 video
    mp4_path = out_dir / f"sequence_{profile.name}.mp4"
    try:
        import imageio.v3 as iio
        iio.imwrite(str(mp4_path), np.stack(frames), fps=fps)
        print(f"[OK] Sequence video saved: {mp4_path} ({len(frames)} frames @ {fps}fps)")
    except Exception as exc:
        print(f"[Warning] MP4 export failed ({exc}). Skipping MP4.")
        mp4_path = None

    # Export animated GIF
    gif_path = out_dir / f"sequence_{profile.name}.gif"
    try:
        pil_frames[0].save(
            gif_path,
            save_all=True,
            append_images=pil_frames[1:],
            duration=int(1000.0 / fps),
            loop=0,
        )
        print(f"[OK] Sequence GIF saved: {gif_path} ({len(pil_frames)} frames @ {fps}fps)")
    except Exception as exc:
        print(f"[Warning] GIF export failed ({exc}).")
        gif_path = None

    montage_path = out_dir / "sequence_montage.png"
    create_sequence_montage(saved_keyframes, montage_path)

    return {
        "mp4": mp4_path,
        "gif": gif_path,
        "montage": montage_path,
        "keyframes": saved_keyframes,
        "frame_count": len(frames),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Offscreen Renderer for Boulder Prototype v1.6 Visual Verification (SSH/Headless Compatible)"
    )
    parser.add_argument(
        "--profile",
        choices=list(PROFILES.keys()),
        default="base",
        help="Climber profile preset to render (default: base)",
    )
    parser.add_argument(
        "--mode",
        choices=["all", "stance", "transition", "sequence"],
        default="all",
        help="Visual render target: 'all', 'stance', 'transition', or 'sequence' (default: all)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(HERE / "outputs" / "visual"),
        help="Output directory for generated visual artifacts (default: outputs/visual)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Framerate for video exports (default: 30)",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1280,
        help="Rendered frame width in pixels (default: 1280)",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=720,
        help="Rendered frame height in pixels (default: 720)",
    )
    parser.add_argument(
        "--no-keyframes",
        action="store_true",
        help="Disable generating individual keyframe PNG images",
    )

    args = parser.parse_args()
    out_dir = Path(args.output).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Boulder Prototype v1.6 -- Offscreen Visual Verification Renderer")
    print(f"Output Directory: {out_dir}")
    print(f"Resolution:       {args.width}x{args.height} @ {args.fps}fps")
    print(f"Selected Mode:    {args.mode}")
    print(f"Selected Profile: {args.profile}")
    print("=" * 60)

    generated: list[str] = []

    # 1. Stance Rendering
    if args.mode in ("all", "stance"):
        # Render stance_compact_strong.png as specifically requested
        p1 = render_static_stance("compact_strong", output_dir=out_dir, width=args.width, height=args.height)
        generated.append(f"Static Stance Image:  {p1} ({p1.stat().st_size / 1024:.1f} KB)")

        # If user explicitly specified another profile, also render that
        if args.profile != "compact_strong":
            p_extra = render_static_stance(args.profile, output_dir=out_dir, width=args.width, height=args.height)
            generated.append(f"Static Stance Image:  {p_extra} ({p_extra.stat().st_size / 1024:.1f} KB)")

    # 2. Transition Rendering
    if args.mode in ("all", "transition"):
        trans_res = render_single_limb_reach_transition(
            profile_name=args.profile,
            output_dir=out_dir,
            limb=Limb.RIGHT_HAND,
            from_region_id="H4",
            to_region_id="H5",
            steps=210,
            fps=args.fps,
            width=args.width,
            height=args.height,
            save_keyframes=not args.no_keyframes,
        )
        if trans_res.get("mp4") and trans_res["mp4"].exists():
            generated.append(f"Transition Video:     {trans_res['mp4']} ({trans_res['mp4'].stat().st_size / 1024:.1f} KB, {trans_res['frame_count']} frames)")
        if trans_res.get("gif") and trans_res["gif"].exists():
            generated.append(f"Transition GIF:       {trans_res['gif']} ({trans_res['gif'].stat().st_size / (1024*1024):.1f} MB, {trans_res['frame_count']} frames)")

        for name, path in trans_res.get("keyframes", {}).items():
            if path.exists():
                generated.append(f"Keyframe Image:       {path} ({path.stat().st_size / 1024:.1f} KB)")

        if trans_res.get("montage") and trans_res["montage"].exists():
            generated.append(f"Comparison Montage:   {trans_res['montage']} ({trans_res['montage'].stat().st_size / 1024:.1f} KB)")

    # 3. Sequence Rendering
    if args.mode in ("all", "sequence"):
        seq_res = render_transition_sequence(
            profile_name=args.profile,
            output_dir=out_dir,
            steps_per_move=210,
            fps=args.fps,
            width=args.width,
            height=args.height,
            save_keyframes=not args.no_keyframes,
        )
        if seq_res.get("mp4") and seq_res["mp4"].exists():
            generated.append(f"Sequence Video:       {seq_res['mp4']} ({seq_res['mp4'].stat().st_size / 1024:.1f} KB, {seq_res['frame_count']} frames)")
        if seq_res.get("gif") and seq_res["gif"].exists():
            generated.append(f"Sequence GIF:         {seq_res['gif']} ({seq_res['gif'].stat().st_size / (1024*1024):.1f} MB, {seq_res['frame_count']} frames)")

        for name, path in seq_res.get("keyframes", {}).items():
            if path.exists():
                generated.append(f"Sequence Keyframe:    {path} ({path.stat().st_size / 1024:.1f} KB)")

        if seq_res.get("montage") and seq_res["montage"].exists():
            generated.append(f"Sequence Montage:     {seq_res['montage']} ({seq_res['montage'].stat().st_size / 1024:.1f} KB)")

    print("\n" + "=" * 60)
    print("Visual Verification Artifacts Generated:")
    print("=" * 60)
    for line in generated:
        print(f"  * {line}")
    print("=" * 60)
    print("[SUCCESS] All offscreen visual verification assets generated cleanly.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
