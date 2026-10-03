from __future__ import annotations

import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))

from boulder_v1 import (
    STATIC_STANCE_TARGETS,
    ClimberProfile,
    GripController,
    build_mjcf,
    can_attach,
    compile_model,
    compute_pose_control,
    initialize_episode,
    make_synthetic_scene,
    setup_static_stance,
    simulate_static_stance,
)
from boulder_v1.grasp import GraspManager
from boulder_v1.runtime import _import_mujoco, mujoco_available, run_pose_control, smoke_step
from boulder_v1.schema import Affordance, Limb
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
        grip_capacity=850.0,
    )
    compact_strong = ClimberProfile(
        name="compact_strong",
        upper_arm_length=0.28,
        forearm_length=0.24,
        thigh_length=0.39,
        shin_length=0.37,
        rom_scale=1.08,
        strength_scale=1.15,
        grip_capacity=1000.0,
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
        mujoco = _import_mujoco()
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

        print("\n--- Prototype v1.3: Contact & Grasp Foundation Demo ---")
        # Demonstrate contact eligibility
        h3 = scene.region("H3")
        eligible = can_attach(Limb.LEFT_HAND, h3, h3.position, (0.0, 1.0, 0.0))
        ineligible_limb = can_attach(Limb.LEFT_FOOT, h3, h3.position, (0.0, 1.0, 0.0))
        print(f"Contact eligibility check (H3): Hand={eligible}, Foot={ineligible_limb}")

        for profile in (long_reach, compact_strong):
            xml = build_mjcf(scene, profile)
            model = compile_model(xml)
            data = mujoco.MjData(model)
            stance_res = simulate_static_stance(model, data, scene, profile, steps=400, check_grip=False)
            print(
                f"{profile.name} static stance: steps={stance_res.steps} "
                f"finite={stance_res.finite} supported={stance_res.supported} "
                f"root_z={stance_res.final_root_z:+.3f}m "
                f"LH_load={stance_res.left_hand_load:.1f}N RH_load={stance_res.right_hand_load:.1f}N "
                f"LH_attached={stance_res.left_hand_attached} RH_attached={stance_res.right_hand_attached}"
            )

        # Demonstrate real-physics breakable grip: actual MuJoCo constraint load drives detach
        xml = build_mjcf(scene, long_reach)
        model = compile_model(xml)
        data = mujoco.MjData(model)
        gm = setup_static_stance(model, data, scene, profile=long_reach)
        for _ in range(30):
            compute_pose_control(model, data, target_pose=STATIC_STANCE_TARGETS, kp=20.0, kd=2.0)
            mujoco.mj_step(model, data)

        real_load = gm.get_grasp_load(Limb.LEFT_HAND)
        weak_prof = ClimberProfile(name="weak", grip_capacity=50.0)
        dec_weak = gm.evaluate_and_update(weak_prof)
        weak_detached = not gm.is_attached(Limb.LEFT_HAND)

        gm.attach(Limb.LEFT_HAND, h3, force=True)
        dec_strong = gm.evaluate_and_update(compact_strong)
        strong_held = gm.is_attached(Limb.LEFT_HAND)

        print(
            f"Real physics breakable grip test (actual MuJoCo LH load = {real_load:.1f} N):\n"
            f"  weak profile (cap={dec_weak[Limb.LEFT_HAND].effective_capacity:.1f} N): "
            f"maintain={dec_weak[Limb.LEFT_HAND].maintain} -> physically detached={weak_detached}\n"
            f"  compact_strong (cap={dec_strong[Limb.LEFT_HAND].effective_capacity:.1f} N): "
            f"maintain={dec_strong[Limb.LEFT_HAND].maintain} -> physically held={strong_held}"
        )

        print("\n--- Prototype v1.5: Retargeting, 3-Point Support & Reach Transition ---")
        from boulder_v1 import (
            simulate_single_limb_reach,
            simulate_three_point_support,
            solve_retargeted_stance,
        )

        retarget_res = solve_retargeted_stance(model, scene, long_reach)
        print(
            f"Stance Retargeter ({long_reach.name}): converged={retarget_res.converged} "
            f"iters={retarget_res.iterations} "
            f"max_err={max(retarget_res.errors.values()) * 1000.0:.2f}mm"
        )

        support_manager = initialize_episode(model, data, scene, profile=long_reach)
        three_pt_res = simulate_three_point_support(
            model, data, scene, long_reach, released_limb=Limb.RIGHT_HAND, steps=200,
            manager=support_manager,
        )
        print(
            f"3-Point Support ({long_reach.name}, RH released): "
            f"finite={three_pt_res.finite} supported={three_pt_res.supported} "
            f"min_z={three_pt_res.min_root_z:.3f}m "
            f"LH_load={three_pt_res.supporting_loads[Limb.LEFT_HAND]:.1f}N"
        )

        reach_data = mujoco.MjData(model)
        reach_manager = initialize_episode(model, reach_data, scene, profile=long_reach, attach_feet=True)
        reach_res = simulate_single_limb_reach(
            model, reach_data, scene, long_reach, limb=Limb.RIGHT_HAND, steps=200,
            manager=reach_manager,
        )
        print(
            f"Single-Limb Reach ({long_reach.name}, RH): "
            f"success={reach_res.success} status={reach_res.status.value} "
            f"steps={reach_res.steps} duration={reach_res.duration:.3f}s "
            f"finite={reach_res.finite} supported={reach_res.supported} "
            f"eligibility={reach_res.eligibility_detected} reattached={reach_res.reattached} "
            f"final_z={reach_res.final_root_z:.3f}m\n"
            f"Phases traversed: {' -> '.join(reach_res.phase_history)}"
        )
    else:
        print("MuJoCo package is not installed in this environment; runtime compile/step smoke test skipped.")
        print("Install with: pip install 'mujoco>=3.2,<4'")


if __name__ == "__main__":
    main()
