from __future__ import annotations

from dataclasses import dataclass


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
