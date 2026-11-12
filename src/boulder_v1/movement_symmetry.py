"""Pure 718-feature reflection and canonical LF views; never mirror live state.

The retained 36-feature target-relative block is deliberately invariant. The new
47-feature goal block is not: its deterministic world frame needs a column sign
correction as well as the usual body-space polar reflection.
"""
from collections.abc import Mapping
from numbers import Integral

import numpy as np

from .bilateral_symmetry import reflect_observation as reflect_bilateral_observation
from .movement_preparation import FEATURE_SIZE
from .weight_shift_posture import MOTOR_NAMES, _root_rotation


OBSERVATION_SIZE = FEATURE_SIZE + 671


def reflect_observation(obs, layout, motor_names, *, xp=np):
    """Reflect raw floating (...,718) values, with static layout/motor names.

    ``layout`` is the original physical 718-feature layout, including
    movement_preparation_goal=[0,47]. The suffix delegates to the frozen 671
    reflection with offsets shifted back by 47. Its qpos is raw endpoint qpos
    (GpuClimbingEnv._observe), so qpos[3:7] is the actual root wxyz quaternion,
    not an orientation residual relative to the source pose.

    With M=diag(-1,1,1), goal position/normal become M*v and the row-major body
    target frame becomes M*F*D. D=diag(-1,1,1) when the deterministic world
    tangent uses X, otherwise D=diag(1,-1,1). Half sizes, scenario, objective,
    phase, and measured readiness remain unchanged. NumPy/JAX/JIT supported.
    """
    values = xp.asarray(obs)
    if values.ndim < 1 or values.shape[-1] != OBSERVATION_SIZE:
        raise ValueError("Require raw movement observations with last dimension 718")
    if not xp.issubdtype(values.dtype, xp.floating):
        raise ValueError("Movement observations must have a floating dtype")
    if not isinstance(layout, Mapping):
        raise ValueError("Require the complete physical movement observation layout")
    for name, bounds in layout.items():
        if (not isinstance(bounds, (tuple, list)) or len(bounds) != 2
                or any(not isinstance(v, Integral) or isinstance(v, bool) for v in bounds)):
            raise ValueError("Layout bounds must be integer [start, end] pairs: "+name)
    if tuple(layout.get("movement_preparation_goal", ())) != (0, FEATURE_SIZE):
        raise ValueError("Require movement_preparation_goal=[0,47] in the complete physical layout")
    suffix_layout = {name: (lo-FEATURE_SIZE, hi-FEATURE_SIZE)
        for name, (lo, hi) in layout.items() if name != "movement_preparation_goal"}
    suffix = reflect_bilateral_observation(values[..., FEATURE_SIZE:], suffix_layout, motor_names, xp=xp)
    polar = xp.asarray([-1, 1, 1], dtype=values.dtype)
    normal = values[..., 25:28]
    frame = values[..., 28:37].reshape(values.shape[:-1] + (3, 3))
    qpos_lo, _ = layout["qpos"]
    rotation = _root_rotation(values[..., qpos_lo+3:qpos_lo+7], xp)
    world_normal = (rotation @ normal[..., None])[..., 0]
    alignment = xp.abs(world_normal)
    # R.T/R reconstruction can perturb tied axes. The stored tangent identifies
    # the chosen axis among near ties, including exact axis-aligned normals.
    world_tangent = (rotation @ frame[..., :, :1])[..., 0]
    tied = alignment <= xp.min(alignment, axis=-1, keepdims=True) + 8*xp.finfo(values.dtype).eps
    axis = xp.argmax(xp.where(tied, xp.abs(world_tangent), -1), axis=-1)
    tangent_sign = xp.where(axis == 0, -1, 1).astype(values.dtype)
    columns = xp.stack((tangent_sign, -tangent_sign, xp.ones_like(tangent_sign)), axis=-1)
    reflected_frame = frame * polar[:, None] * columns[..., None, :]
    prefix = xp.concatenate((values[..., :12], values[..., [13, 12, 15, 14, 16]],
        values[..., [18, 17]], values[..., 19:22], values[..., 22:25]*polar,
        normal*polar, reflected_frame.reshape(values.shape[:-1] + (9,)), values[..., 37:FEATURE_SIZE]), axis=-1)
    return xp.concatenate((prefix, suffix), axis=-1)


def canonicalize_observation(obs, layout, motor_names, target_foot=None, *, xp=np):
    """RF reflects to LF; LF is bitwise unchanged, before normalization.

    By default use the exact goal prefix RF one-hot [0,1], not world parity or
    the next-contact limb. An optional integer LF/RF index (0/1) broadcasts to
    obs.shape[:-1]; callers using physical State.moving select RF with moving==3.
    No observation, layout, physical state, or action history is mutated.
    """
    values = xp.asarray(obs)
    reflected = reflect_observation(values, layout, motor_names, xp=xp)
    if target_foot is None:
        mask = (values[..., 17] == 0) & (values[..., 18] == 1)
    else:
        foot = xp.asarray(target_foot)
        if not xp.issubdtype(foot.dtype, xp.integer):
            raise ValueError("target_foot must contain integer LF/RF indices 0/1")
        mask = xp.broadcast_to(foot, values.shape[:-1]) == 1
    return xp.where(mask[..., None], reflected, values)


def reflect_action(action, motor_names, *, xp=np):
    """Involutive 25-motor signed permutation plus unchanged support scalar.

    Roll/yaw signs negate after left/right exchange. This is an action-coordinate
    transform, not clipping, finite-value repair, decoding, or state reflection.
    """
    values = xp.asarray(action)
    if values.ndim < 1 or values.shape[-1] != 26 or not xp.issubdtype(values.dtype, xp.floating):
        raise ValueError("Require floating motor action carriers with last dimension 26")
    names = tuple(motor_names)
    if len(names) != 25 or set(names) != set(MOTOR_NAMES):
        raise ValueError("Require the original 25 named baseline motors")
    joint = [names.index("right_"+name[5:]) if name.startswith("left_") else
        names.index("left_"+name[6:]) if name.startswith("right_") else i
        for i, name in enumerate(names)]
    signs = [-1 if name.endswith(("_roll", "_yaw")) else 1 for name in names]
    return xp.take(values, xp.asarray([*joint, 25]), axis=-1)*xp.asarray([*signs, 1], dtype=values.dtype)
