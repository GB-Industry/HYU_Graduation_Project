#!/usr/bin/env python3
"""Offscreen observation of authoritative static and transition simulations."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from enum import Enum
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))

from boulder_v1 import (
    ClimberProfile,
    GraspManager,
    Limb,
    TransitionObservation,
    TransitionPhase,
    TransitionRequest,
    build_mjcf,
    compile_model,
    execute_transition_sequence,
    initialize_episode,
    make_synthetic_scene,
    simulate_static_stance,
)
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
    """Ensure MJCF declares a framebuffer capable of the existing image sizes."""
    if "<visual>" not in xml:
        return xml.replace(
            "</mujoco>",
            '  <visual><global offwidth="1920" offheight="1080"/></visual>\n</mujoco>',
        )
    return xml


def _configure_camera(cam: Any, model: Any) -> None:
    center = model.stat.center
    cam.lookat[0] = float(center[0])
    cam.lookat[1] = float(center[1] - 0.20)
    cam.lookat[2] = float(center[2] * 0.94)
    cam.distance = float(model.stat.extent * 0.96)
    cam.elevation = -9.0
    cam.azimuth = 108.0


def _render_frame(mujoco: Any, model: Any, data: Any, scratch: Any,
                  renderer: Any, camera: Any) -> Image.Image:
    # Forward refreshes derived rendering state, but must not change live solver state.
    mujoco.mj_copyData(scratch, model, data)
    mujoco.mj_forward(model, scratch)
    renderer.update_scene(scratch, camera=camera)
    return Image.fromarray(renderer.render())


def _draw_hud(img: Image.Image, title: str, profile_name: str, metadata: dict[str, Any]) -> Image.Image:
    draw = ImageDraw.Draw(img, "RGBA")
    draw.rectangle([(18, 18), (min(img.width - 18, 798), min(img.height - 10, 172))], fill=(12, 18, 28, 220),
                   outline=(50, 90, 140, 240), width=2)
    status = metadata["status_label"]
    color = (255, 140, 100) if status.startswith("FAILURE/") else (240, 245, 255)
    draw.text((32, 26), f"{title} | {profile_name}", fill=(240, 245, 255))
    draw.text((32, 46), status, fill=color)
    if "limb" in metadata:
        move = (f"Move {metadata['move_index'] + 1}/{metadata['total_moves']}: "
                f"{metadata['limb']} {metadata['source_hold']} -> {metadata['target_hold']}")
    else:
        move = "Observation only; no stability certificate"
    draw.text((32, 66), move, fill=(190, 225, 255))
    draw.text((32, 86), f"Phase: {metadata['phase'] or 'not_started'}", fill=(190, 225, 255))
    contacts = metadata["contact_configuration"]
    c_str = " ".join(f"{label}:{contacts.get(limb.value, '-')}" for label, limb in
                     (("LH", Limb.LEFT_HAND), ("RH", Limb.RIGHT_HAND),
                      ("LF", Limb.LEFT_FOOT), ("RF", Limb.RIGHT_FOOT)))
    draw.text((32, 106), f"Attachments: {c_str}", fill=(210, 230, 245))
    sim_time, root_z = metadata["time"], metadata["root_pos"][2]
    time_text = f"{sim_time:.3f}s" if sim_time is not None and math.isfinite(sim_time) else "nonfinite"
    root_text = f"{root_z:+.3f}m" if root_z is not None and math.isfinite(root_z) else "nonfinite"
    draw.text((32, 126), f"Step {metadata['steps']} | t={time_text} | z={root_text}", fill=(210, 230, 245))
    if metadata.get("pose_available") is False:
        draw.text((32, 146), "POSE UNAVAILABLE: nonfinite state", fill=(255, 140, 100))
    elif metadata.get("reason"):
        draw.text((32, 146), metadata["reason"], fill=color)
    return img


def _json_value(value: Any) -> Any:
    """Serialize snapshots, including nonfinite failures, as portable strict JSON."""
    if is_dataclass(value):
        return _json_value(asdict(value))
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {_json_value(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (set, frozenset)):
        return sorted(_json_value(v) for v in value)
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_value(v) for v in value]
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def render_static_stance(
    profile_name: str = "compact_strong",
    output_dir: Path | None = None,
    width: int = 1280,
    height: int = 720,
) -> Path:
    """Observe the authoritative static simulator without certifying stability."""
    mujoco = _import_mujoco()
    profile = PROFILES.get(profile_name, PROFILES["base"])
    out_dir = output_dir or (HERE / "outputs" / "visual")
    out_dir.mkdir(parents=True, exist_ok=True)
    scene = make_synthetic_scene()
    model = compile_model(_ensure_offscreen_framebuffer(build_mjcf(scene, profile)))
    data = mujoco.MjData(model)
    manager = initialize_episode(model, data, scene, profile=profile)
    result = simulate_static_stance(model, data, scene, profile, steps=40, manager=manager)
    metadata = _json_value({
        "status_label": "STATIC OBSERVATION",
        "phase": None,
        "steps": result.steps,
        "time": float(data.time),
        "root_pos": tuple(data.qpos[:3]),
        "finite": result.finite,
        "pose_available": result.finite,
        "contact_configuration": manager.contact_configuration(),
        "active_attachments": manager.active_attachments(),
    })
    camera = mujoco.MjvCamera()
    _configure_camera(camera, model)
    renderer = mujoco.Renderer(model, height=height, width=width)
    try:
        img = (_render_frame(mujoco, model, data, mujoco.MjData(model), renderer, camera)
               if result.finite else Image.new("RGB", (width, height), color=(10, 14, 22)))
        _draw_hud(img, "Static Stance", profile.name, metadata)
        out_file = out_dir / f"stance_{profile.name}.png"
        img.save(out_file)
    finally:
        renderer.close()
    manifest = {"profile": profile.name, "resolution": (width, height),
                "endpoint": out_file, "observation": metadata, "physics_result": result}
    (out_dir / f"stance_{profile.name}.json").write_text(
        json.dumps(_json_value(manifest), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[ARTIFACT] Static observation: {out_file} ({width}x{height})")
    return out_file


def generate_transition_montage(
    keyframe_paths: dict[str, Path],
    output_path: Path,
    annotations: dict[str, str] | None = None,
    *,
    columns: int = 4,
) -> Path | None:
    """Arrange observed keyframes, including partial runs and actual terminal outcomes."""
    if not keyframe_paths:
        return None
    out_path = Path(output_path)
    if out_path.is_dir() or out_path.suffix == "":
        out_path = out_path / "transition_montage.png"
    cell_w, cell_h = 640, 360
    rows = max(2, math.ceil(len(keyframe_paths) / columns))
    montage = Image.new("RGB", (cell_w * columns, cell_h * rows), color=(10, 14, 22))
    for idx, (name, path) in enumerate(keyframe_paths.items()):
        with Image.open(path) as image:
            tile = image.convert("RGB").resize((cell_w, cell_h), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(tile, "RGBA")
        draw.rectangle([(8, cell_h - 36), (cell_w - 8, cell_h - 8)], fill=(12, 18, 28, 210),
                       outline=(50, 90, 140, 200), width=1)
        draw.text((16, cell_h - 30), (annotations or {}).get(name, name), fill=(255, 220, 80))
        montage.paste(tile, ((idx % columns) * cell_w, (idx // columns) * cell_h))
    montage.save(out_path)
    return out_path


def create_sequence_montage(
    keyframe_paths: dict[str, Path],
    out_path: Path,
    annotations: dict[str, str] | None = None,
) -> Path | None:
    return generate_transition_montage(keyframe_paths, out_path, annotations, columns=2)


def _render_transitions(
    profile_name: str,
    output_dir: Path | None,
    requests: list[TransitionRequest],
    fps: int,
    width: int,
    height: int,
    save_keyframes: bool,
    *,
    sequence: bool,
) -> dict[str, Any]:
    """Run one authoritative sequence; the callback only observes its state and events."""
    mujoco = _import_mujoco()
    profile = PROFILES.get(profile_name, PROFILES["base"])
    out_dir = output_dir or (HERE / "outputs" / "visual")
    out_dir.mkdir(parents=True, exist_ok=True)
    scene = make_synthetic_scene()
    model = compile_model(_ensure_offscreen_framebuffer(build_mjcf(scene, profile)))
    data = mujoco.MjData(model)
    manager = initialize_episode(model, data, scene, profile=profile, attach_feet=True)
    scratch = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    _configure_camera(camera, model)
    prefix = "sequence" if sequence else "transition"
    title = "Multi-Limb Sequence (No Reset)" if sequence else "Single-Limb Transition"
    endpoint_path = out_dir / f"{prefix}_{profile.name}_endpoint.png"
    pil_frames: list[Image.Image] = []
    frame_metadata: list[dict[str, Any]] = []
    saved_keyframes: dict[str, Path] = {}
    keyframe_metadata: dict[str, dict[str, Any]] = {}
    annotations: dict[str, str] = {}
    last_phases: dict[int, TransitionPhase | None] = {}
    phase_names = {
        TransitionPhase.INITIAL_STANCE: "transition_00_initial.png",
        TransitionPhase.PRE_SHIFT: "transition_01_pre_shift.png",
        TransitionPhase.RELEASE_LIMB: "transition_02_release.png",
        TransitionPhase.SUPPORT_PHASE: "transition_03_support.png",
        TransitionPhase.REACH_PHASE: "transition_04_reach.png",
        TransitionPhase.ATTACH_PHASE: "transition_05_attach.png",
        TransitionPhase.STABILIZED_STANCE: "transition_06_stabilized.png",
    }
    renderer = mujoco.Renderer(model, height=height, width=width)

    def on_frame(observation: TransitionObservation, observed_data: Any, gm: GraspManager) -> None:
        terminal = observation.result is not None
        phase_changed = last_phases.get(observation.move_index) != observation.phase
        last_phases[observation.move_index] = observation.phase
        # Retain sequence subsampling, but never omit initial, phase-event, or terminal frames.
        if sequence and observation.steps % 2 and not terminal and not phase_changed:
            return
        label = observation.status.value
        if terminal and not observation.result.success:
            label = f"FAILURE/{label}"
        metadata = _json_value({
            "move_index": observation.move_index,
            "total_moves": observation.total_moves,
            "limb": observation.request.limb,
            "source_hold": observation.request.source_hold,
            "target_hold": observation.request.target_hold,
            "phase": observation.phase,
            "steps": observation.steps,
            "time": observation.state.time,
            "root_pos": observation.state.root_pos,
            "finite": observation.state.finite,
            "pose_available": observation.state.finite,
            "status": observation.status,
            "status_label": label,
            "terminal": terminal,
            "reason": observation.result.reason if terminal else "",
            "contact_configuration": gm.contact_configuration(),
            "active_attachments": gm.active_attachments(),
            "attachment_loads": observation.state.attachment_loads,
        })
        # Never forward invalid geometry into a recovered or fabricated pose.
        img = (_render_frame(mujoco, model, observed_data, scratch, renderer, camera)
               if observation.state.finite else Image.new("RGB", (width, height), color=(10, 14, 22)))
        _draw_hud(img, title, profile.name, metadata)
        pil_frames.append(img)
        frame_metadata.append(metadata)
        key = None
        if terminal:
            img.save(endpoint_path)
            if sequence:
                abbreviations = {Limb.RIGHT_HAND: "rh", Limb.LEFT_HAND: "lh",
                                 Limb.LEFT_FOOT: "lf", Limb.RIGHT_FOOT: "rf"}
                index = observation.move_index + 1
                key = f"{index:02d}_move{index}_{abbreviations[observation.request.limb]}"
            else:
                key = "transition_endpoint.png"
        elif observation.phase is None:
            if observation.move_index == 0:
                key = "00_initial" if sequence else "transition_00_initial.png"
        elif not sequence:
            key = phase_names[observation.phase]
        if save_keyframes and key is not None and key not in saved_keyframes:
            name = f"sequence_{key}.png" if sequence else key
            path = out_dir / name
            img.save(path)
            saved_keyframes[key] = path
            keyframe_metadata[key] = metadata
            annotations[key] = (f"{label} | {metadata['limb']} {metadata['source_hold']} -> "
                                f"{metadata['target_hold']} | {metadata['phase'] or 'not_started'}")

    try:
        physics_result = execute_transition_sequence(
            model=model, data=data, scene=scene, profile=profile, requests=requests,
            manager=manager, frame_callback=on_frame,
        )
    finally:
        renderer.close()

    mp4_path = out_dir / f"{prefix}_{profile.name}.mp4"
    gif_path = out_dir / f"{prefix}_{profile.name}.gif"
    export_errors: dict[str, str] = {}
    try:
        import imageio.v3 as iio
        iio.imwrite(str(mp4_path), np.stack([np.asarray(img) for img in pil_frames]), fps=fps)
    except Exception as exc:
        export_errors["mp4"] = str(exc)
        print(f"[WARNING] MP4 export failed: {exc}")
        mp4_path = None
    try:
        pil_frames[0].save(gif_path, save_all=True, append_images=pil_frames[1:],
                           duration=int(1000.0 / fps), loop=0)
    except Exception as exc:
        export_errors["gif"] = str(exc)
        print(f"[WARNING] GIF export failed: {exc}")
        gif_path = None
    montage_name = ("sequence_montage.png" if sequence else
                    "transition_montage.png" if profile.name == "base" else
                    f"transition_montage_{profile.name}.png")
    montage_path = generate_transition_montage(
        saved_keyframes, out_dir / montage_name, annotations, columns=2 if sequence else 4)
    last_result = physics_result.transition_results[-1]
    metadata = _json_value({
        "profile": profile.name,
        "resolution": (width, height),
        "fps": fps,
        "requests": requests,
        "physics_result": physics_result,
        "success": physics_result.success,
        "status": last_result.status,
        "frame_count": len(pil_frames),
        "frames": frame_metadata,
        "keyframes": keyframe_metadata,
        "endpoint": frame_metadata[-1],
        "artifacts": {"endpoint": endpoint_path, "mp4": mp4_path, "gif": gif_path,
                      "montage": montage_path, "keyframes": saved_keyframes},
        "export_errors": export_errors,
    })
    manifest_path = out_dir / f"{prefix}_{profile.name}.json"
    manifest_path.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[{frame_metadata[-1]['status_label']}] {last_result.reason}")
    print(f"[ARTIFACT] Endpoint: {endpoint_path}; manifest: {manifest_path}")
    return {
        "mp4": mp4_path,
        "gif": gif_path,
        "keyframes": saved_keyframes,
        "montage": montage_path,
        "endpoint": endpoint_path,
        "manifest": manifest_path,
        "metadata": metadata,
        "physics_result": physics_result,
        "success": physics_result.success,
        "status": last_result.status,
        "frame_count": len(pil_frames),
        "resolution": (width, height),
        "reattached": (last_result.target_captured
                       and physics_result.final_contact_configuration.get(last_result.limb) == last_result.target_hold),
        "eligibility_detected": last_result.eligibility_detected,
    }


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
    request = TransitionRequest(limb=limb, source_hold=from_region_id,
                                target_hold=to_region_id, steps=steps)
    return _render_transitions(profile_name, output_dir, [request], fps, width, height,
                               save_keyframes, sequence=False)


def render_transition_sequence(
    profile_name: str = "base",
    output_dir: Path | None = None,
    steps_per_move: int = 210,
    fps: int = 30,
    width: int = 1280,
    height: int = 720,
    save_keyframes: bool = True,
) -> dict[str, Any]:
    moves = [
        TransitionRequest(limb=Limb.RIGHT_HAND, source_hold="H4", target_hold="H5", steps=steps_per_move),
        TransitionRequest(limb=Limb.LEFT_FOOT, source_hold="H1", target_hold="H6", steps=steps_per_move),
        TransitionRequest(limb=Limb.LEFT_HAND, source_hold="H3", target_hold="H7", steps=steps_per_move),
    ]
    return _render_transitions(profile_name, output_dir, moves, fps, width, height,
                               save_keyframes, sequence=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Headless observation of Boulder Prototype physics")
    parser.add_argument("--profile", choices=list(PROFILES), default="base")
    parser.add_argument("--mode", choices=["all", "stance", "transition", "sequence"], default="all")
    parser.add_argument("--output", default=str(HERE / "outputs" / "visual"))
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--steps", type=int, default=210, help="Physics step budget per transition")
    parser.add_argument("--no-keyframes", action="store_true")
    args = parser.parse_args()
    out_dir = Path(args.output).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    failed = False
    if args.mode in ("all", "stance"):
        render_static_stance("compact_strong", output_dir=out_dir, width=args.width, height=args.height)
        if args.profile != "compact_strong":
            render_static_stance(args.profile, output_dir=out_dir, width=args.width, height=args.height)
    for mode, render in (("transition", render_single_limb_reach_transition),
                         ("sequence", render_transition_sequence)):
        if args.mode not in ("all", mode):
            continue
        options = {"steps" if mode == "transition" else "steps_per_move": args.steps}
        result = render(profile_name=args.profile, output_dir=out_dir, fps=args.fps,
                        width=args.width, height=args.height, save_keyframes=not args.no_keyframes,
                        **options)
        failed |= not result["physics_result"].success
    print("[ARTIFACTS] Rendering complete; physics outcomes are recorded in the manifests.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
