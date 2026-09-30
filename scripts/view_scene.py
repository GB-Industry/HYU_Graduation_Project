from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))

from boulder_v1 import (
    ClimberProfile,
    END_EFFECTOR_SITE_NAMES,
    END_EFFECTOR_SITES,
    GraspManager,
    STATIC_STANCE_TARGETS,
    build_mjcf,
    compile_model,
    compute_pose_control,
    get_end_effector_positions,
    make_synthetic_scene,
    mujoco_available,
    run_pose_control,
    setup_static_stance,
    simulate_static_stance,
)
from boulder_v1.runtime import _import_mujoco

PROFILES: dict[str, ClimberProfile] = {
    "base": ClimberProfile(name="base"),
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
}


def is_ssh_session() -> bool:
    return bool(
        os.environ.get("SSH_CLIENT")
        or os.environ.get("SSH_TTY")
        or os.environ.get("SSH_CONNECTION")
    )


def configure_camera(cam: Any, model: Any) -> None:
    """Configure default viewer camera framing wall, holds, and humanoid.

    Derives lookat point and viewing distance dynamically from model.stat
    (scene bounding center and extent) rather than hard-coded screen coordinates.
    """
    center = model.stat.center
    extent = model.stat.extent

    # Center camera between wall (y ~ 0.05) and humanoid climber (y ~ -0.55)
    cam.lookat[0] = float(center[0])
    cam.lookat[1] = float(center[1] - 0.30)
    cam.lookat[2] = float(center[2] * 0.95)

    # Frame the full extent with comfortable margin
    cam.distance = float(extent * 1.15)
    cam.elevation = -12.0
    cam.azimuth = 105.0


def print_mode_banner(mode: str) -> None:
    print("=" * 60)
    if mode == "stance":
        print("[Viewer Mode: STANCE (Deterministic Static 4-Point Climbing Stance)]")
        print("Selection Note: Selected via CLI flag '--mode stance'.")
        print("                (This cannot be toggled from within the MuJoCo GUI window)")
        print("Physics:        REAL free-root physics under full gravity (NO root weld).")
        print("Grasp:          Left hand attached to H3, right hand attached to H4")
        print("                via MuJoCo connect equality constraints.")
        print("Feet:           Left foot resting on H1, right foot resting on H2")
        print("                via passive contact.")
        print("Actuation:      Deterministic joint hold controller maintaining climbing pose.")
    elif mode == "pose":
        print("[Viewer Mode: POSE (Actuator & Morphology Visualization)]")
        print("Selection Note: Selected via CLI flag '--mode pose'.")
        print("                (This cannot be toggled from within the MuJoCo GUI window)")
        print("Stabilization:  Temporary root support is ACTIVE for debug visualization.")
        print("                Enables inspecting joint actuation, morphology, and end-effector")
        print("                sites without falling under gravity.")
        print("                (NOTE: This is NOT a balance controller; hold grasp constraints")
        print("                 are demonstrated in '--mode stance').")
    else:
        print("[Viewer Mode: FREE (Real Free-Root Physics)]")
        print("Selection Note: Selected via CLI flag '--mode free'.")
        print("                (This cannot be toggled from within the MuJoCo GUI window)")
        print("Stabilization:  NONE (Unconstrained free-root physics under gravity).")
        print("                Falling to the floor is expected as the character has no")
        print("                standing balance policy or hold attachments yet.")
    print("=" * 60)


def validate_scene_headlessly(
    profile_name: str = "base",
    mode: str = "stance",
    steps: int = 400,
    verbose: bool = True,
) -> bool:
    def _log(msg: str = "") -> None:
        if verbose:
            print(msg)

    profile = PROFILES.get(profile_name, PROFILES["base"])
    scene = make_synthetic_scene()
    xml = build_mjcf(scene, profile)
    model = compile_model(xml)
    mujoco = _import_mujoco()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    _log("=" * 60)
    _log(f"=== Boulder Prototype Scene & Model Validation ({profile.name}) ===")
    _log(f"Mode: {mode.upper()}")
    _log("=" * 60)
    _log(f"Scene: {scene.metadata.get('name', 'boulder_scene')}")
    _log(f"  Walls: {len(scene.walls)} ({', '.join(w.id for w in scene.walls)})")
    _log(
        f"  Contact Regions: {len(scene.contact_regions)} "
        f"({', '.join(r.id for r in scene.contact_regions)})"
    )
    _log(f"  Actuated Joints: nu={model.nu}, nq={model.nq}, nv={model.nv}")

    _log("\n--- End-Effector Sites Inspection ---")
    ee_positions = get_end_effector_positions(model, data)
    for site_name in END_EFFECTOR_SITE_NAMES:
        site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        if site_id < 0:
            raise RuntimeError(f"Required end-effector site '{site_name}' missing from model!")
        pos = ee_positions[site_name]
        _log(
            f"  [OK] Site {site_name:18s} (id={site_id:2d}): "
            f"world pos = ({pos[0]:+.3f}, {pos[1]:+.3f}, {pos[2]:+.3f}) m"
        )

    if mode == "stance":
        _log("\n--- Deterministic Static Four-Point Stance Verification ---")
        result = simulate_static_stance(model, data, scene, profile, steps=steps)
        _log(f"  Steps simulated:     {result.steps} ({result.time:.3f} s)")
        _log(f"  Numerically finite:  {result.finite}")
        _log(f"  Supported on wall:   {result.supported} (final root z = {result.final_root_z:+.3f} m)")
        _log(f"  Left hand attached:  {result.left_hand_attached} (load = {result.left_hand_load:.1f} N)")
        _log(f"  Right hand attached: {result.right_hand_attached} (load = {result.right_hand_load:.1f} N)")

        if not result.finite:
            raise RuntimeError("Static stance simulation resulted in non-finite values!")
        if not result.supported:
            raise RuntimeError("Climber fell from wall in static stance simulation!")
    else:
        _log("\n--- Deterministic Pose Control Sanity Check ---")
        stabilize_root = (mode == "pose")
        res = run_pose_control(xml, steps=steps, stabilize_root=stabilize_root)
        _log(f"  Root stabilization:  {stabilize_root}")
        _log(f"  Simulation steps:    {res.steps} ({res.time:.3f} s simulated)")
        _log(f"  Initial mean error:  {math.degrees(res.initial_error):.2f} deg")
        _log(f"  Final mean error:    {math.degrees(res.final_error):.2f} deg")
        _log(f"  Error reduced:       {res.error_reduced}")
        _log(f"  Numerically finite:  {res.finite}")

        if not res.finite:
            raise RuntimeError("Pose control sanity check resulted in non-finite values!")
        if not res.error_reduced:
            raise RuntimeError("Pose control failed to reduce error toward target pose!")

    _log("\n[SUCCESS] Headless physics, morphology, end-effector, and grasp foundation verified.\n")
    return True


def launch_visual_viewer(
    profile_name: str = "base",
    mode: str = "stance",
    duration: float | None = None,
) -> int:
    profile = PROFILES.get(profile_name, PROFILES["base"])
    scene = make_synthetic_scene()
    xml = build_mjcf(scene, profile)
    model = compile_model(xml)
    mujoco = _import_mujoco()
    data = mujoco.MjData(model)

    import mujoco.viewer

    print_mode_banner(mode)
    print("Elements displayed:")
    print(f"  - Wall ({scene.walls[0].id})")
    print(f"  - Holds / Contact Regions: {len(scene.contact_regions)} holds with visual markers")
    print("  - Humanoid Climber with 4 high-contrast end-effector sites:")
    for name in END_EFFECTOR_SITE_NAMES:
        print(f"      * {name}")
    print("\nControls:")
    print("  - Left click + drag: Rotate camera")
    print("  - Right click + drag: Pan camera")
    print("  - Scroll wheel: Zoom")
    print("  - Space: Pause / Unpause simulation")
    print("  - Close window or Ctrl+C to exit")
    print("=" * 60)

    if mode == "stance":
        setup_static_stance(model, data, scene)
    init_root_qpos = data.qpos[0:7].copy()

    with mujoco.viewer.launch_passive(model, data) as viewer:
        configure_camera(viewer.cam, model)
        viewer.sync()

        start_time = time.time()
        while viewer.is_running():
            step_start = time.time()
            if mode == "stance":
                compute_pose_control(model, data, target_pose=STATIC_STANCE_TARGETS, kp=20.0, kd=2.0)
            elif mode == "pose":
                compute_pose_control(model, data)
                # Temporary root support for debug visualization only (v1.2.1)
                data.qpos[0:7] = init_root_qpos
                data.qvel[0:6] = 0.0

            mujoco.mj_step(model, data)

            if mode == "pose":
                data.qpos[0:7] = init_root_qpos
                data.qvel[0:6] = 0.0

            viewer.sync()
            if duration is not None and (time.time() - start_time) >= duration:
                break
            elapsed = time.time() - step_start
            time_until_next = model.opt.timestep - elapsed
            if time_until_next > 0:
                time.sleep(time_until_next)

    print("[Viewer] Window closed cleanly.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="MuJoCo 3D Scene Viewer for Boulder Prototype v1.3: Contact & Grasp Foundation"
    )
    parser.add_argument(
        "--profile",
        choices=list(PROFILES.keys()),
        default="base",
        help="Climber profile preset to visualize (default: base)",
    )
    parser.add_argument(
        "--mode",
        choices=["stance", "pose", "free", "passive"],
        default="stance",
        help=(
            "Simulation mode: "
            "'stance' (deterministic static 4-point climbing stance with active grasps; real free-root physics under gravity), "
            "'pose' (actuator/morphology visualization with temporary root support), or "
            "'free' (unconstrained free-root physics under gravity; falling expected)"
        ),
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional duration in seconds to run viewer before closing (default: run until closed)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run headless verification without attempting to open any graphical window",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Force visual viewer launch even if SSH session is detected",
    )

    args = parser.parse_args()
    if args.mode in ("free", "passive"):
        normalized_mode = "free"
    elif args.mode == "pose":
        normalized_mode = "pose"
    else:
        normalized_mode = "stance"

    if not mujoco_available():
        print("Error: MuJoCo is not installed in this environment.")
        print("Install with: pip install 'mujoco>=3.2,<4'")
        return 1

    if args.headless:
        validate_scene_headlessly(profile_name=args.profile, mode=normalized_mode)
        return 0

    if is_ssh_session() and not args.gui:
        print("[Notice] SSH remote session detected.")
        print("Windows desktop window stations are not directly accessible over standard SSH.")
        print("Performing complete headless verification of model, sites, and control...\n")
        validate_scene_headlessly(profile_name=args.profile, mode=normalized_mode)
        print("=" * 60)
        print("TO LAUNCH THE 3D VISUAL VIEWER ON LOCAL WINDOWS:")
        print(f"1. Open a PowerShell or CMD terminal on your local Windows desktop.")
        print(f"2. Navigate to: {HERE}")
        print(f"3. Run:")
        print(f"   .venv\\Scripts\\python.exe scripts\\view_scene.py --profile {args.profile} --mode {normalized_mode}")
        print("=" * 60)
        return 0

    try:
        return launch_visual_viewer(
            profile_name=args.profile,
            mode=normalized_mode,
            duration=args.duration,
        )
    except Exception as exc:
        print(f"\n[Warning] Graphical viewer launch was unable to open a window: {exc}")
        print("Falling back to headless scene and physics validation...\n")
        validate_scene_headlessly(profile_name=args.profile, mode=normalized_mode)
        print("To launch the visual viewer, run from a local interactive Windows terminal:")
        print(f"   .venv\\Scripts\\python.exe scripts\\view_scene.py --profile {args.profile} --mode {normalized_mode}")
        return 0


if __name__ == "__main__":
    sys.exit(main())
