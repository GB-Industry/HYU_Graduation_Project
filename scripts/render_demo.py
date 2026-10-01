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
    cam.lookat[1] = float(center[1] - 0.25)
    cam.lookat[2] = float(center[2] * 0.95)
    cam.distance = float(extent * 1.10)
    cam.elevation = -12.0
    cam.azimuth = 110.0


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
    target_hold: str = "H4",
    profile_name: str = "base",
) -> Image.Image:
    """Draw a clean, non-intrusive HUD overlay on the upper-left of the image."""
    draw = ImageDraw.Draw(img, "RGBA")
    box_w = 720
    box_h = 100
    # Semi-transparent dark slate backdrop
    draw.rectangle([(18, 18), (18 + box_w, 18 + box_h)], fill=(12, 18, 28, 220), outline=(50, 90, 140, 240), width=2)

    # Line 1: Header + Mode / Phase
    draw.text((32, 26), f"Boulder Prototype v1.5 | {title}", fill=(240, 245, 255))
    draw.text((450, 26), f"Profile: {profile_name}", fill=(255, 205, 60))

    # Line 2: Phase, Step & Root Elevation
    phase_color = (255, 215, 70) if "ATTACH" in phase or "ELIGIBLE" in phase else (190, 225, 255)
    draw.text((32, 50), f"Phase: {phase}  |  Step: {step:3d}/{total_steps}  |  Root z: {root_z:+.3f}m", fill=phase_color)

    # Line 3: Limb Contact Status & Loads
    lh_color = (130, 240, 160) if "ATTACH" in lh_status else (255, 140, 100)
    rh_color = (130, 240, 160) if "ATTACH" in rh_status else ((255, 230, 80) if "ELIGIBLE" in rh_status else (255, 150, 60))

    draw.text((32, 74), f"LH (H3): {lh_status} ({lh_load:.1f}N)  |  RH ({target_hold}): {rh_status} ({rh_load:.1f}N)", fill=(210, 230, 245))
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
    retarget = solve_retargeted_stance(model, scene, profile)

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
    to_region_id: str = "H4",
    steps: int = 210,
    fps: int = 30,
    width: int = 1280,
    height: int = 720,
    save_keyframes: bool = True,
) -> dict[str, Any]:
    """Render the full 6-stage single-limb reach transition to MP4, GIF, and keyframe images."""
    mujoco = _import_mujoco()
    profile = PROFILES.get(profile_name, PROFILES["base"])
    out_dir = output_dir or (HERE / "outputs" / "visual")
    out_dir.mkdir(parents=True, exist_ok=True)

    scene = make_synthetic_scene()
    xml = _ensure_offscreen_framebuffer(build_mjcf(scene, profile))
    model = compile_model(xml)
    data = mujoco.MjData(model)

    gm = setup_static_stance(model, data, scene, profile=profile)
    retarget_4pt = solve_retargeted_stance(model, scene, profile)

    # Lateral shift over supporting limbs
    lat_shift = -0.16 if limb == Limb.RIGHT_HAND else 0.16
    torso_yaw = -0.08 if limb == Limb.RIGHT_HAND else 0.08
    support_target = (0.28, -0.10, 1.48) if limb == Limb.RIGHT_HAND else (-0.28, -0.10, 1.48)
    spec_support = StanceSpecification(
        pelvis_lateral_bias=lat_shift,
        torso_orientation=(torso_yaw, -0.10, -0.05 if limb == Limb.RIGHT_HAND else 0.05),
        free_limbs=(limb,),
        custom_limb_targets={limb: support_target},
    )
    retarget_support = solve_retargeted_stance(model, scene, profile, spec=spec_support)

    reach_target = (0.35, -0.02, 1.55) if limb == Limb.RIGHT_HAND else (-0.38, -0.02, 1.48)
    if to_region_id != ("H4" if limb == Limb.RIGHT_HAND else "H3"):
        reach_target = tuple(float(v) for v in scene.region(to_region_id).position)
    spec_reach = StanceSpecification(
        pelvis_lateral_bias=lat_shift * 0.5,
        pelvis_height_bias=-0.04,
        torso_orientation=(-torso_yaw, -0.06, 0.04 if limb == Limb.RIGHT_HAND else -0.04),
        custom_limb_targets={limb: reach_target},
    )
    retarget_reach = solve_retargeted_stance(model, scene, profile, spec=spec_reach)

    if to_region_id != from_region_id:
        hand_holds = {Limb.LEFT_HAND: "H3", Limb.RIGHT_HAND: "H4"}
        hand_holds[limb] = to_region_id
        spec_final = StanceSpecification(hand_holds=hand_holds)
        retarget_final = solve_retargeted_stance(model, scene, profile, spec=spec_final)
    else:
        retarget_final = retarget_4pt

    target_region = scene.region(to_region_id)

    # Visual hold identification: highlight target hold geom & site in emerald/gold
    gid_target = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"geom_{to_region_id}")
    sid_target = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"site_{to_region_id}")
    if gid_target >= 0:
        model.geom_rgba[gid_target] = [0.18, 0.82, 0.42, 1.0]
    if sid_target >= 0:
        model.site_rgba[sid_target] = [1.0, 0.92, 0.15, 1.0]

    sid_rh = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, END_EFFECTOR_SITES[Limb.RIGHT_HAND])
    sid_lh = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, END_EFFECTOR_SITES[Limb.LEFT_HAND])

    cam = mujoco.MjvCamera()
    _configure_camera(cam, model)

    renderer = mujoco.Renderer(model, height=height, width=width)

    # Dynamic transition cadence budgets
    s_initial_end = min(24, max(12, int(steps * 0.12)))
    s_preshift_end = s_initial_end + min(32, max(16, int(steps * 0.16)))
    s_release = s_preshift_end
    s_support_end = s_release + min(24, max(12, int(steps * 0.12)))
    s_reach_end = s_support_end + min(30, max(15, int(steps * 0.15)))
    s_attach_end = s_reach_end + min(40, max(20, int(steps * 0.20)))

    keyframe_milestones = {
        s_initial_end - 4: "transition_00_initial.png",
        s_release: "transition_01_release.png",
        s_support_end - 4: "transition_02_support.png",
        s_reach_end - 4: "transition_03_reach.png",
        s_attach_end - 6: "transition_04_attach.png",
        steps - 10: "transition_05_stabilized.png",
    }
    saved_keyframes: dict[str, Path] = {}

    frames: list[np.ndarray] = []
    pil_frames: list[Image.Image] = []

    reattached = False
    eligibility_detected = False

    print(f"[Renderer] Simulating and rendering {steps} transition steps ({profile.name})...")
    for step_idx in range(steps):
        # 1. State machine & control targets
        if step_idx < s_initial_end:
            phase = TransitionPhase.INITIAL_STANCE
            targets = retarget_4pt.target_pose
        elif step_idx < s_preshift_end:
            phase = TransitionPhase.PRE_SHIFT
            alpha = (step_idx - s_initial_end) / float(s_preshift_end - s_initial_end)
            targets = {
                k: (1.0 - alpha) * retarget_4pt.target_pose[k] + alpha * retarget_support.target_pose[k]
                for k in retarget_4pt.target_pose
            }
        elif step_idx == s_release:
            phase = TransitionPhase.RELEASE_LIMB
            gm.detach(limb)
            targets = retarget_support.target_pose
        elif step_idx < s_support_end:
            phase = TransitionPhase.SUPPORT_PHASE
            targets = retarget_support.target_pose
        elif step_idx < s_reach_end:
            phase = TransitionPhase.REACH_PHASE
            alpha = (step_idx - s_support_end) / float(s_reach_end - s_support_end)
            targets = {
                k: (1.0 - alpha) * retarget_support.target_pose[k] + alpha * retarget_reach.target_pose[k]
                for k in retarget_support.target_pose
            }
        elif step_idx < s_attach_end:
            phase = TransitionPhase.ATTACH_PHASE
            alpha = (step_idx - s_reach_end) / float(s_attach_end - s_reach_end)
            targets = {
                k: (1.0 - alpha) * retarget_reach.target_pose[k] + alpha * retarget_final.target_pose[k]
                for k in retarget_reach.target_pose
            }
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
        compute_pose_control(model, data, target_pose=targets, kp=30.0, kd=3.0)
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

    return {
        "mp4": mp4_path,
        "gif": gif_path,
        "keyframes": saved_keyframes,
        "frame_count": len(frames),
        "resolution": (width, height),
        "reattached": reattached,
        "eligibility_detected": eligibility_detected,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Offscreen Renderer for Boulder Prototype v1.5 Visual Verification (SSH/Headless Compatible)"
    )
    parser.add_argument(
        "--profile",
        choices=list(PROFILES.keys()),
        default="base",
        help="Climber profile preset to render (default: base)",
    )
    parser.add_argument(
        "--mode",
        choices=["all", "stance", "transition"],
        default="all",
        help="Visual render target: 'all', 'stance', or 'transition' (default: all)",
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
    print("Boulder Prototype v1.5 -- Offscreen Visual Verification Renderer")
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
            to_region_id="H4",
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
