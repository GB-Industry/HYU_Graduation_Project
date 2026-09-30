from __future__ import annotations

import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))

from boulder_v1 import ClimberProfile, GripController, build_mjcf, make_synthetic_scene
from boulder_v1.runtime import mujoco_available, run_pose_control, smoke_step
from boulder_v1.visualize import render_profile_comparison


def main() -> None:
    scene = make_synthetic_scene()
    long_reach = ClimberProfile(
        name="long_reach_lower_grip",
        upper_arm_length=0.34,
        forearm_length=0.30,
        thigh_length=0.44,
        shin_length=0.42,
        rom_scale=0.95,
        strength_scale=0.92,
        grip_capacity=450.0,
    )
    compact_strong = ClimberProfile(
        name="compact_strong",
        upper_arm_length=0.28,
        forearm_length=0.24,
        thigh_length=0.39,
        shin_length=0.37,
        rom_scale=1.08,
        strength_scale=1.15,
        grip_capacity=680.0,
    )

    outputs = HERE / "outputs"
    outputs.mkdir(exist_ok=True)
    (outputs / "scene.json").write_text(json.dumps(scene.to_dict(), indent=2), encoding="utf-8")

    for profile in (long_reach, compact_strong):
        xml = build_mjcf(scene, profile)
        (outputs / f"model_{profile.name}.xml").write_text(xml, encoding="utf-8")

    render_profile_comparison(scene, [long_reach, compact_strong], outputs / "profile_binding.png")

    grip_controller = GripController()
    grip_region = scene.region("H3")
    grip_results = {}
    for profile in (long_reach, compact_strong):
        decision = grip_controller.evaluate(
            profile, grip_region, (0.0, 1.0, 0.0), required_load=500.0
        )
        grip_results[profile.name] = {
            "required_load": decision.required_load,
            "effective_capacity": decision.effective_capacity,
            "maintain": decision.maintain,
            "utilization": decision.utilization,
        }
    (outputs / "grip_demo.json").write_text(json.dumps(grip_results, indent=2), encoding="utf-8")

    print("Generated canonical scene, two profile-conditioned MJCF models, and schematic image.")
    if mujoco_available():
        for profile in (long_reach, compact_strong):
            xml = build_mjcf(scene, profile)
            result = smoke_step(xml, steps=200)
            print(profile.name, result)
            ctrl_result = run_pose_control(xml, steps=300)
            print(
                f"{profile.name} pose control: steps={ctrl_result.steps} "
                f"initial_err={ctrl_result.initial_error:.3f}rad final_err={ctrl_result.final_error:.3f}rad "
                f"error_reduced={ctrl_result.error_reduced} finite={ctrl_result.finite} "
                f"sites={list(ctrl_result.end_effector_positions.keys())}"
            )
    else:
        print("MuJoCo package is not installed in this environment; runtime compile/step smoke test skipped.")
        print("Install with: pip install 'mujoco>=3.2,<4'")


if __name__ == "__main__":
    main()
