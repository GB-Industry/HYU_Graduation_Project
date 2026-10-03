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
    Limb,
    STATIC_STANCE_TARGETS,
    build_mjcf,
    compile_model,
    compute_pose_control,
    get_end_effector_positions,
    make_synthetic_scene,
    mujoco_available,
    run_pose_control,
    setup_static_stance,
    simulate_single_limb_reach,
    simulate_static_stance,
    simulate_three_point_support,
    solve_retargeted_stance,
    StanceSpecification,
    TransitionRequest,
    execute_transition_sequence,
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
    elif mode == "sequence":
        print("[Viewer Mode: SEQUENCE (Deterministic Multi-Limb Sequence Without Reset)]")
        print("Selection Note: Selected via CLI flag '--mode sequence'.")
        print("Physics:        REAL continuous physical simulation without resets between moves.")
        print("Sequence:       Move 1: RH H4 -> H5 | Move 2: LF H1 -> H6 | Move 3: LH H3 -> H7")
        print("Grasp:          Dynamic multi-limb equality attachments on hands and feet.")
    elif mode == "transition":
        print("[Viewer Mode: TRANSITION (Deterministic Single-Limb Reach Transition)]")
        print("Selection Note: Selected via CLI flag '--mode transition'.")
        print("                (This cannot be toggled from within the MuJoCo GUI window)")
        print("Physics:        REAL free-root physics under full gravity (NO root weld).")
        print("Cadence:        6-stage deterministic transition sequence:")
        print("                initial_stance -> release_limb -> support_phase -> reach_phase -> attach_phase -> stabilized_stance")
        print("Grasp:          Dynamic detach and deterministic reattachment via GraspManager.")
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

    if mode == "sequence":
        _log("\n--- Deterministic Multi-Limb Sequence Verification (No Reset) ---")
        gm = setup_static_stance(model, data, scene, profile=profile, attach_feet=True)
        trans_steps = max(steps, 150)
        moves = [
            TransitionRequest(limb=Limb.RIGHT_HAND, source_hold="H4", target_hold="H5", steps=trans_steps),
            TransitionRequest(limb=Limb.LEFT_FOOT, source_hold="H1", target_hold="H6", steps=trans_steps),
            TransitionRequest(limb=Limb.LEFT_HAND, source_hold="H3", target_hold="H7", steps=trans_steps),
        ]
        seq_res = execute_transition_sequence(model, data, scene, profile, moves, manager=gm)
        _log(f"  Success:            {seq_res.success}")
        _log(f"  Completed moves:    {seq_res.completed_moves} / {len(moves)}")
        _log(f"  Total time:         {seq_res.total_time:.3f} s (monotonic, no reset)")
        _log(f"  Final root z:       {seq_res.final_state_summary.root_pos[2]:+.3f} m")
        _log(f"  Final contacts:     {', '.join(f'{l.value}:{h}' for l, h in seq_res.final_contact_configuration.items())}")
        if not seq_res.success:
            raise RuntimeError(f"Sequence execution failed on move {seq_res.failed_move_index}!")
    elif mode == "transition":
        _log("\n--- Deterministic Single-Limb Reach Transition Verification ---")
        trans_steps = max(steps, 150)
        result = simulate_single_limb_reach(model, data, scene, profile, steps=trans_steps)
        _log(f"  Steps simulated:      {result.steps} ({result.time:.3f} s)")
        _log(f"  Numerically finite:   {result.finite}")
        _log(f"  Supported on wall:    {result.supported} (final root z = {result.final_root_z:+.3f} m)")
        _log(f"  Eligibility detected: {result.eligibility_detected}")
        _log(f"  Limb reattached:      {result.reattached}")
        _log(f"  Phase sequence:       {' -> '.join(result.phase_history)}")
        _log(f"  LH active load:       {result.attachment_loads[Limb.LEFT_HAND]:.1f} N")
        _log(f"  RH active load:       {result.attachment_loads[Limb.RIGHT_HAND]:.1f} N")

        if not result.finite:
            raise RuntimeError("Reach transition resulted in non-finite values!")
        if not result.supported:
            raise RuntimeError("Climber fell below 0.8m during reach transition!")
        if not result.reattached:
            raise RuntimeError("Limb failed to reattach to hold during reach transition!")
    elif mode == "stance":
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

    gm = None
    if mode in ("stance", "transition"):
        gm = setup_static_stance(model, data, scene, profile=profile)
    init_root_qpos = data.qpos[0:7].copy()

    if mode == "transition":
        spec_4pt = StanceSpecification(pelvis_wall_distance=0.52)
        retarget_4pt = solve_retargeted_stance(model, scene, profile, spec=spec_4pt)
        spec_preshift = StanceSpecification(
            pelvis_wall_distance=0.52,
            pelvis_lateral_bias=-0.16,
            torso_orientation=(-0.08, -0.10, -0.05),
            hand_holds={Limb.LEFT_HAND: "H3", Limb.RIGHT_HAND: "H4"},
        )
        retarget_preshift = solve_retargeted_stance(model, scene, profile, spec=spec_preshift)
        spec_support = StanceSpecification(
            pelvis_wall_distance=0.52,
            pelvis_lateral_bias=-0.16,
            torso_orientation=(-0.08, -0.10, -0.05),
            free_limbs=(Limb.RIGHT_HAND,),
            custom_limb_targets={Limb.RIGHT_HAND: (0.28, -0.10, 1.50)},
        )
        retarget_support = solve_retargeted_stance(model, scene, profile, spec=spec_support)

        spec_final = StanceSpecification(
            pelvis_wall_distance=0.52,
            hand_holds={Limb.LEFT_HAND: "H3", Limb.RIGHT_HAND: "H5"},
        )
        retarget_final = solve_retargeted_stance(model, scene, profile, spec=spec_final)

        reach_target_pose = retarget_support.target_pose.copy()
        for k in retarget_final.target_pose:
            reach_target_pose[k] = 0.5 * retarget_support.target_pose[k] + 0.5 * retarget_final.target_pose[k]
        reach_target_pose["right_shoulder_pitch"] = 1.48
        reach_target_pose["right_shoulder_roll"] = -0.05
        reach_target_pose["right_shoulder_yaw"] = 0.05
        reach_target_pose["right_elbow"] = 0.65
        reach_target_pose["right_wrist"] = 0.0

        target_h5 = scene.region("H5")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        configure_camera(viewer.cam, model)
        viewer.sync()

        start_time = time.time()
        step_count = 0
        while viewer.is_running():
            step_start = time.time()
            if mode == "transition":
                cycle = step_count % 240
                if cycle == 0:
                    setup_static_stance(model, data, scene, profile=profile, manager=gm)
                elif cycle == 56 and gm is not None:
                    gm.detach(Limb.RIGHT_HAND)
                elif 116 <= cycle < 156 and gm is not None:
                    if not gm.is_attached(Limb.RIGHT_HAND):
                        if gm.can_attach(Limb.RIGHT_HAND, target_h5, max_distance=0.15):
                            gm.attach(Limb.RIGHT_HAND, target_h5)

                if cycle < 24:
                    t = retarget_4pt.target_pose
                elif cycle < 56:
                    alpha = (cycle - 24) / 32.0
                    t = {k: (1.0 - alpha) * retarget_4pt.target_pose[k] + alpha * retarget_preshift.target_pose[k] for k in retarget_4pt.target_pose}
                elif cycle < 76:
                    t = retarget_support.target_pose
                elif cycle < 116:
                    alpha = (cycle - 76) / 40.0
                    t = {k: (1.0 - alpha) * retarget_support.target_pose[k] + alpha * reach_target_pose[k] for k in retarget_support.target_pose}
                elif cycle < 156:
                    alpha = (cycle - 116) / 40.0
                    t = {k: (1.0 - alpha) * reach_target_pose[k] + alpha * retarget_final.target_pose[k] for k in reach_target_pose}
                else:
                    t = retarget_final.target_pose

                compute_pose_control(model, data, target_pose=t, kp=30.0, kd=3.0)
                step_count += 1
            elif mode == "stance":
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
        description="MuJoCo 3D Scene Viewer for Boulder Prototype v1.5: Retargeting, 3-Point Support & Reach Transition"
    )
    parser.add_argument(
        "--profile",
        choices=list(PROFILES.keys()),
        default="base",
        help="Climber profile preset to visualize (default: base)",
    )
    parser.add_argument(
        "--mode",
        choices=["stance", "transition", "sequence", "pose", "free", "passive"],
        default="stance",
        help=(
            "Simulation mode: "
            "'stance' (deterministic static 4-point climbing stance with active grasps; real free-root physics under gravity), "
            "'transition' (deterministic single-limb reach and reattach transition under free-root physics), "
            "'sequence' (deterministic multi-limb transition sequence without simulation reset), "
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
    elif args.mode == "transition":
        normalized_mode = "transition"
    elif args.mode == "sequence":
        normalized_mode = "sequence"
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
