from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from .mjcf_builder import END_EFFECTOR_SITE_NAMES

DEFAULT_TARGET_POSE: dict[str, float] = {
    # Torso / Waist
    "waist_yaw": 0.0,
    "waist_pitch": 0.087266,   # ~5 deg forward lean
    "waist_roll": 0.0,
    # Arms
    "left_shoulder_pitch": 0.785398,   # +45 deg forward reach
    "left_shoulder_roll": 0.261799,    # +15 deg abduction
    "left_shoulder_yaw": 0.0,
    "left_elbow": 1.047198,            # +60 deg flexion
    "left_wrist": 0.0,
    "right_shoulder_pitch": 0.785398,  # +45 deg forward reach
    "right_shoulder_roll": -0.261799,  # -15 deg abduction
    "right_shoulder_yaw": 0.0,
    "right_elbow": 1.047198,           # +60 deg flexion
    "right_wrist": 0.0,
    # Legs
    "left_hip_pitch": 0.523599,        # +30 deg flexion
    "left_hip_roll": 0.174533,         # +10 deg abduction
    "left_hip_yaw": 0.0,
    "left_knee": 0.785398,             # +45 deg flexion
    "left_ankle_pitch": -0.261799,     # -15 deg dorsiflexion
    "left_ankle_roll": 0.0,
    "right_hip_pitch": 0.523599,       # +30 deg flexion
    "right_hip_roll": -0.174533,       # -10 deg abduction
    "right_hip_yaw": 0.0,
    "right_knee": 0.785398,            # +45 deg flexion
    "right_ankle_pitch": -0.261799,    # -15 deg dorsiflexion
    "right_ankle_roll": 0.0,
}


def mujoco_available() -> bool:
    try:
        import mujoco  # noqa: F401
    except ModuleNotFoundError:
        return False
    return True


def _import_mujoco():
    try:
        import mujoco
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "MuJoCo is not installed. Install the optional runtime with: "
            "pip install 'mujoco>=3.2,<4'"
        ) from exc
    return mujoco


def compile_model(xml: str):
    mujoco = _import_mujoco()
    return mujoco.MjModel.from_xml_string(xml)


@dataclass(frozen=True)
class SmokeResult:
    steps: int
    time: float
    nq: int
    nv: int
    nu: int
    finite: bool


def smoke_step(xml: str, steps: int = 200) -> SmokeResult:
    if steps <= 0:
        raise ValueError("steps must be positive")
    mujoco = _import_mujoco()
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    for _ in range(steps):
        mujoco.mj_step(model, data)
    values = list(data.qpos) + list(data.qvel)
    finite = all(float("-inf") < float(v) < float("inf") for v in values)
    return SmokeResult(steps=steps, time=float(data.time), nq=model.nq, nv=model.nv, nu=model.nu, finite=finite)


def get_end_effector_positions(model: Any, data: Any) -> dict[str, tuple[float, float, float]]:
    _import_mujoco()
    positions: dict[str, tuple[float, float, float]] = {}
    for name in END_EFFECTOR_SITE_NAMES:
        pos = data.site(name).xpos
        positions[name] = (float(pos[0]), float(pos[1]), float(pos[2]))
    return positions


def compute_pose_control(
    model: Any,
    data: Any,
    target_pose: dict[str, float] | None = None,
    kp: float = 5.0,
    kd: float = 0.5,
) -> None:
    mujoco = _import_mujoco()
    targets = target_pose if target_pose is not None else DEFAULT_TARGET_POSE
    for i in range(model.nu):
        jid = int(model.actuator_trnid[i, 0])
        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
        if not jname:
            continue
        qadr = int(model.jnt_qposadr[jid])
        vadr = int(model.jnt_dofadr[jid])
        target_val = targets.get(jname, 0.0)
        curr_pos = float(data.qpos[qadr])
        curr_vel = float(data.qvel[vadr])
        u = kp * (target_val - curr_pos) - kd * curr_vel
        ctrl_min, ctrl_max = float(model.actuator_ctrlrange[i, 0]), float(model.actuator_ctrlrange[i, 1])
        data.ctrl[i] = max(ctrl_min, min(ctrl_max, u))


@dataclass(frozen=True)
class PoseControlResult:
    steps: int
    time: float
    initial_error: float
    final_error: float
    error_reduced: bool
    finite: bool
    end_effector_positions: dict[str, tuple[float, float, float]]


def run_pose_control(
    xml: str,
    target_pose: dict[str, float] | None = None,
    steps: int = 400,
    kp: float = 5.0,
    kd: float = 0.5,
    stabilize_root: bool = False,
) -> PoseControlResult:
    if steps <= 0:
        raise ValueError("steps must be positive")
    mujoco = _import_mujoco()
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    targets = target_pose if target_pose is not None else DEFAULT_TARGET_POSE

    mujoco.mj_forward(model, data)
    init_root_qpos = data.qpos[0:7].copy() if stabilize_root else None

    # Initial joint tracking error
    initial_errors: list[float] = []
    for jname, target_val in targets.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0:
            qadr = int(model.jnt_qposadr[jid])
            initial_errors.append(abs(target_val - float(data.qpos[qadr])))
    initial_error = float(sum(initial_errors) / len(initial_errors)) if initial_errors else 0.0

    # Simulate steps under deterministic PD pose control
    for _ in range(steps):
        compute_pose_control(model, data, targets, kp=kp, kd=kd)
        if stabilize_root and init_root_qpos is not None:
            data.qpos[0:7] = init_root_qpos
            data.qvel[0:6] = 0.0
        mujoco.mj_step(model, data)
        if stabilize_root and init_root_qpos is not None:
            data.qpos[0:7] = init_root_qpos
            data.qvel[0:6] = 0.0

    # Final joint tracking error
    final_errors: list[float] = []
    for jname, target_val in targets.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0:
            qadr = int(model.jnt_qposadr[jid])
            final_errors.append(abs(target_val - float(data.qpos[qadr])))
    final_error = float(sum(final_errors) / len(final_errors)) if final_errors else 0.0

    values = list(data.qpos) + list(data.qvel)
    ee_positions = get_end_effector_positions(model, data)
    ee_finite = all(math.isfinite(c) for pos in ee_positions.values() for c in pos)
    finite = all(math.isfinite(float(v)) for v in values) and ee_finite

    return PoseControlResult(
        steps=steps,
        time=float(data.time),
        initial_error=initial_error,
        final_error=final_error,
        error_reduced=final_error < initial_error,
        finite=finite,
        end_effector_positions=ee_positions,
    )

