from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any

import numpy as np

from .grasp import GraspManager, setup_static_stance
from .retargeter import StanceSpecification, solve_retargeted_stance
from .runtime import _import_mujoco, compute_pose_control
from .schema import BoulderScene, ClimberProfile, Limb


class TransitionPhase(str, Enum):
    INITIAL_STANCE = "initial_stance"
    PRE_SHIFT = "pre_shift"
    RELEASE_LIMB = "release_limb"
    SUPPORT_PHASE = "support_phase"
    REACH_PHASE = "reach_phase"
    ATTACH_PHASE = "attach_phase"
    STABILIZED_STANCE = "stabilized_stance"


@dataclass(frozen=True)
class ThreePointSupportResult:
    """Outcome of deterministic 3-point wall support test with one released limb."""

    steps: int
    time: float
    finite: bool
    supported: bool
    released_limb: Limb
    supporting_attached: dict[Limb, bool]
    supporting_loads: dict[Limb, float]
    min_root_z: float
    final_root_z: float


def simulate_three_point_support(
    model: Any,
    data: Any,
    scene: BoulderScene,
    profile: ClimberProfile,
    released_limb: Limb = Limb.RIGHT_HAND,
    steps: int = 300,
    settle_steps: int = 40,
    check_grip: bool = False,
    kp: float = 30.0,
    kd: float = 3.0,
    manager: GraspManager | None = None,
) -> ThreePointSupportResult:
    """Simulate and validate deterministic 3-point support under free-root physics.

    Protocol:
      1. Starts from the verified static four-point stance with both hands attached.
      2. Settles for `settle_steps` to establish equilibrium.
      3. Smoothly shifts weight / posture toward supporting limbs (e.g. over LH and footholds).
      4. Detaches `released_limb` via GraspManager.detach().
      5. Simulates under full gravity with a free root (NO artificial root stabilization).
      6. Verifies that the character remains supported on the wall without falling (z > 0.8m).
    """
    mujoco = _import_mujoco()

    # Solve base 4-point stance
    retarget_4pt = solve_retargeted_stance(model, scene, profile)

    # Solve 3-point supporting posture with lateral shift over supporting limbs
    lateral_shift = -0.16 if released_limb == Limb.RIGHT_HAND else 0.16
    torso_yaw = -0.08 if released_limb == Limb.RIGHT_HAND else 0.08
    spec_3pt = StanceSpecification(
        pelvis_lateral_bias=lateral_shift,
        torso_orientation=(torso_yaw, -0.10, -0.05 if released_limb == Limb.RIGHT_HAND else 0.05),
        free_limbs=(released_limb,),
    )
    retarget_3pt = solve_retargeted_stance(model, scene, profile, spec=spec_3pt)

    gm = manager if manager is not None else setup_static_stance(model, data, scene, profile=profile)

    min_root_z = float(data.qpos[2])
    supporting_limbs = [Limb.LEFT_HAND] if released_limb == Limb.RIGHT_HAND else [Limb.RIGHT_HAND]

    shift_steps = 40
    shift_start = settle_steps
    release_step = shift_start + shift_steps

    for step_idx in range(steps):
        if step_idx < shift_start:
            # Stage 1: Initial 4-point stance
            current_targets = retarget_4pt.target_pose
        elif step_idx < release_step:
            # Stage 2: Smooth weight shift toward supporting side
            alpha = (step_idx - shift_start) / float(shift_steps)
            current_targets = {
                k: (1.0 - alpha) * retarget_4pt.target_pose[k] + alpha * retarget_3pt.target_pose[k]
                for k in retarget_4pt.target_pose
            }
        else:
            # Stage 3: Detach released limb at release_step, then maintain 3-point support
            if step_idx == release_step:
                gm.detach(released_limb)
            current_targets = retarget_3pt.target_pose

        compute_pose_control(model, data, target_pose=current_targets, kp=kp, kd=kd)
        mujoco.mj_step(model, data)

        curr_z = float(data.qpos[2])
        if curr_z < min_root_z:
            min_root_z = curr_z

        if check_grip and step_idx >= release_step:
            gm.evaluate_and_update(profile)

    values = list(data.qpos) + list(data.qvel)
    finite = all(math.isfinite(float(v)) for v in values)
    supported = float(data.qpos[2]) > 0.8

    supporting_attached = {limb: gm.is_attached(limb) for limb in supporting_limbs}
    supporting_loads = {limb: gm.get_grasp_load(limb) for limb in supporting_limbs}

    return ThreePointSupportResult(
        steps=steps,
        time=float(data.time),
        finite=finite,
        supported=supported,
        released_limb=released_limb,
        supporting_attached=supporting_attached,
        supporting_loads=supporting_loads,
        min_root_z=min_root_z,
        final_root_z=float(data.qpos[2]),
    )


@dataclass(frozen=True)
class SingleLimbTransitionResult:
    """Outcome of deterministic single-limb reach-and-reattach transition."""

    steps: int
    time: float
    finite: bool
    supported: bool
    limb: Limb
    from_region_id: str
    to_region_id: str
    reattached: bool
    eligibility_detected: bool
    final_root_z: float
    phase_history: tuple[str, ...]
    attachment_loads: dict[Limb, float]


def simulate_single_limb_reach(
    model: Any,
    data: Any,
    scene: BoulderScene,
    profile: ClimberProfile,
    limb: Limb = Limb.RIGHT_HAND,
    from_region_id: str = "H4",
    to_region_id: str = "H5",
    steps: int = 210,
    kp: float = 30.0,
    kd: float = 3.0,
    max_attach_distance: float = 0.15,
    manager: GraspManager | None = None,
) -> SingleLimbTransitionResult:
    """Execute a deterministic 7-stage single-limb release -> reach -> reattach transition.

    Structure:
      1. INITIAL_STANCE: Settle in initial supported 4-point stance.
      2. PRE_SHIFT: Shift pelvis, torso, and center of mass toward support side, reducing released limb load.
      3. RELEASE_LIMB: Detach target limb via real GraspManager.detach() event when load is minimized.
      4. SUPPORT_PHASE: Maintain 3-point free-root support against gravity.
      5. REACH_PHASE: Whole-body coordinated reach (pelvis drive, torso rotation, shoulder opening).
      6. ATTACH_PHASE: Drive arm toward target hold, detect can_attach() eligibility, and attach.
      7. STABILIZED_STANCE: Settle into stabilized four-point stance with both hands secured.

    Preserves free root physics throughout all stages (NO artificial root stabilization).
    """
    mujoco = _import_mujoco()

    # 1. Base 4-point stance
    spec_4pt = StanceSpecification(pelvis_wall_distance=0.52)
    retarget_4pt = solve_retargeted_stance(model, scene, profile, spec=spec_4pt)

    # 2. Pre-shift posture: lateral shift over supporting limbs while all 4 points remain attached
    lat_shift = -0.16 if limb == Limb.RIGHT_HAND else 0.16
    torso_yaw = -0.08 if limb == Limb.RIGHT_HAND else 0.08
    hand_holds_init = {Limb.LEFT_HAND: "H3", Limb.RIGHT_HAND: "H4"}
    spec_preshift = StanceSpecification(
        pelvis_wall_distance=0.52,
        pelvis_lateral_bias=lat_shift,
        torso_orientation=(torso_yaw, -0.10, -0.05 if limb == Limb.RIGHT_HAND else 0.05),
        hand_holds=hand_holds_init,
    )
    retarget_preshift = solve_retargeted_stance(model, scene, profile, spec=spec_preshift)

    # 3. Support posture: lateral shift over supporting limbs with released limb free
    support_target = (0.28, -0.10, 1.50) if limb == Limb.RIGHT_HAND else (-0.28, -0.10, 1.50)
    spec_support = StanceSpecification(
        pelvis_wall_distance=0.52,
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
        spec_final = StanceSpecification(pelvis_wall_distance=0.52, hand_holds=hand_holds)
        retarget_final = solve_retargeted_stance(model, scene, profile, spec=spec_final)

        reach_target_pose = retarget_support.target_pose.copy()
        for k in retarget_final.target_pose:
            reach_target_pose[k] = 0.5 * retarget_support.target_pose[k] + 0.5 * retarget_final.target_pose[k]
        if limb == Limb.RIGHT_HAND:
            reach_target_pose["right_shoulder_pitch"] = 1.48
            reach_target_pose["right_shoulder_roll"] = -0.05
            reach_target_pose["right_shoulder_yaw"] = 0.05
            reach_target_pose["right_elbow"] = 0.65
            reach_target_pose["right_wrist"] = 0.0
        else:
            reach_target_pose["left_shoulder_pitch"] = 1.48
            reach_target_pose["left_shoulder_roll"] = 0.05
            reach_target_pose["left_shoulder_yaw"] = -0.05
            reach_target_pose["left_elbow"] = 0.65
            reach_target_pose["left_wrist"] = 0.0
    else:
        retarget_final = retarget_4pt
        reach_target = (0.35, -0.02, 1.55) if limb == Limb.RIGHT_HAND else (-0.38, -0.02, 1.48)
        spec_reach = StanceSpecification(
            pelvis_wall_distance=0.52,
            pelvis_lateral_bias=lat_shift * 0.5,
            pelvis_height_bias=-0.04,
            torso_orientation=(-torso_yaw, -0.06, 0.04 if limb == Limb.RIGHT_HAND else -0.04),
            custom_limb_targets={limb: reach_target},
        )
        reach_target_pose = solve_retargeted_stance(model, scene, profile, spec=spec_reach).target_pose

    gm = manager if manager is not None else setup_static_stance(model, data, scene, profile=profile)
    target_region = scene.region(to_region_id)

    phase_history: list[str] = []
    eligibility_detected = False
    reattached = False

    # Dynamic transition cadence budgets
    s_initial_end = min(24, max(12, int(steps * 0.12)))
    s_preshift_end = s_initial_end + min(32, max(16, int(steps * 0.16)))
    s_release = s_preshift_end
    s_support_end = s_release + min(20, max(10, int(steps * 0.10)))
    s_reach_end = s_support_end + min(40, max(20, int(steps * 0.20)))
    s_attach_end = s_reach_end + min(40, max(20, int(steps * 0.20)))

    for step_idx in range(steps):
        ctrl_kp, ctrl_kd = kp, kd
        # Determine current phase & control targets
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

        elif step_idx < s_reach_end:
            phase = TransitionPhase.REACH_PHASE
            alpha = (step_idx - s_support_end) / float(s_reach_end - s_support_end)
            targets = {
                k: (1.0 - alpha) * retarget_support.target_pose[k] + alpha * reach_target_pose[k]
                for k in retarget_support.target_pose
            }
            ctrl_kp, ctrl_kd = 35.0, 2.0

        elif step_idx < s_attach_end:
            phase = TransitionPhase.ATTACH_PHASE
            alpha = (step_idx - s_reach_end) / float(s_attach_end - s_reach_end)
            targets = {
                k: (1.0 - alpha) * reach_target_pose[k] + alpha * retarget_final.target_pose[k]
                for k in reach_target_pose
            }
            ctrl_kp, ctrl_kd = 35.0, 2.0

            # Check eligibility and reattach
            can_att = gm.can_attach(limb, target_region, max_distance=max_attach_distance)
            if can_att:
                eligibility_detected = True
                if not reattached:
                    reattached = gm.attach(limb, target_region)

        else:
            phase = TransitionPhase.STABILIZED_STANCE
            targets = retarget_final.target_pose

        if not phase_history or phase_history[-1] != phase.value:
            phase_history.append(phase.value)

        compute_pose_control(model, data, target_pose=targets, kp=ctrl_kp, kd=ctrl_kd)

        # In pre-shift, actively relax the releasing limb actuators in the latter half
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

    values = list(data.qpos) + list(data.qvel)
    finite = all(math.isfinite(float(v)) for v in values)
    final_z = float(data.qpos[2])
    supported = final_z > 0.8

    attachment_loads = {
        Limb.LEFT_HAND: gm.get_grasp_load(Limb.LEFT_HAND),
        Limb.RIGHT_HAND: gm.get_grasp_load(Limb.RIGHT_HAND),
    }

    return SingleLimbTransitionResult(
        steps=steps,
        time=float(data.time),
        finite=finite,
        supported=supported,
        limb=limb,
        from_region_id=from_region_id,
        to_region_id=to_region_id,
        reattached=reattached,
        eligibility_detected=eligibility_detected,
        final_root_z=final_z,
        phase_history=tuple(phase_history),
        attachment_loads=attachment_loads,
    )
