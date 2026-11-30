"""Policy coordinates for the B/C whole-body stance action interface.

The policy still samples ``z = tanh(Gaussian)`` and scores/stores ``z`` as
before. The environment interprets both sampled and deterministic actions as
``a = M @ z`` (``z @ M.T`` for batches), before the existing physical action
interpretation. Do not squash or clip the mixed action. A teacher starts from
its existing physical action ``a`` and solves for ``z`` instead. Neither the
policy distribution nor the joint spans or controller limits change.
"""
from collections.abc import Sequence

import numpy as np


_SIDES = ("left", "right")
_WAIST = ("waist_yaw", "waist_pitch", "waist_roll")
_ARMS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist", "forearm_twist")
_LEGS = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
_MOTORS = frozenset(_WAIST) | {f"{side}_{joint}" for side in _SIDES for joint in (*_ARMS, *_LEGS)}
_NON_MOTOR = ("left_grip", "right_grip", "allocator_bias")
_SIZE = 30


def coordination_matrix(names: Sequence[str], *, mode: str = "coordinated") -> np.ndarray:
    """Return a fresh (30, 30) matrix with physical rows and policy columns.

    Pass the 27 motor joint names in actuator order (grips and allocator bias
    are appended), or all 30 action names in the desired order. ``identity``
    retains the original action interpretation. In ``coordinated`` mode:

    * Each hip-pitch slot is same-leg flexion, with physical hip/knee gains
      (+.80, +.64); +.9375 gives the Native (+.75, +.60) unload witness alone.
      Each knee slot is an orthogonal trim (+.12, -.15) in normalized units.
    * Each ankle-roll slot commands that ankle and a same-sign waist-roll
      contribution. The signs follow the measured Native left-ankle and waist
      responses (negative commands move toward +X); the yaw, pitch and other
      ankle are not mixed in. Waist roll remains an independent trim and can
      cancel the contribution for a pure-ankle teacher action, even at +/-1.
    * Arms, ankle pitch, waist yaw/pitch and the slip-prone hip roll/yaw stay
      independent but attenuated. Hip roll retains the 3-degree trim used by
      the Native outside-edge witness. Grip and allocator channels are unchanged.

    These are fixed directions in normalized action units, not predictions of
    pelvis motion, contact force or task success. See whole-body-stance.md.
    The row L1 bound maps the latent cube into the physical cube. The map is
    invertible onto its image, not onto the entire original physical cube.
    """
    names = tuple(names)
    if len(names) == len(_MOTORS):
        names += _NON_MOTOR
    if len(names) != _SIZE or set(names) != _MOTORS.union(_NON_MOTOR):
        raise ValueError("Expected the 27 B/C motor joint names or all 30 stance action names, without duplicates")

    basis = np.eye(_SIZE)
    if mode == "identity":
        return basis
    if mode != "coordinated":
        raise ValueError("Stance coordination mode must be 'coordinated' or 'identity'")

    index = {name: i for i, name in enumerate(names)}
    scale = np.ones(_SIZE)
    yaw, pitch, roll = (index[name] for name in _WAIST)
    scale[[yaw, pitch, roll]] = (.30, .30, .35)
    for side in _SIDES:
        leg = [index[f"{side}_{joint}"] for joint in _LEGS]
        hip, _, _, knee, _, ankle_roll = leg
        basis[np.ix_([hip, knee], [hip, knee])] = ((1., .8), (.8, -1.))
        basis[roll, ankle_roll] = .12
        scale[leg] = (.80, .22, .12, .15, .35, 1.)
        scale[[index[f"{side}_{joint}"] for joint in _ARMS]] = .25

    return basis * scale[None, :]


def physical_to_policy(action: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Encode physical teacher actions of shape (..., 30), without projection.

    Reject actions outside the mapped cube. Exact boundary witnesses are valid
    as explicit normalized commands, but +/-1 has no finite pre-tanh value.
    For finite pre-tanh labels, separately validate an interior physical
    witness instead of silently clipping the inverse or changing the teacher.
    """
    action = np.asarray(action, dtype=float)
    matrix = np.asarray(matrix, dtype=float)
    if (action.shape[-1:] != (_SIZE,) or not np.isfinite(action).all()
            or np.any(np.abs(action) > 1.)):
        raise ValueError("Expected finite physical stance actions (..., 30) in [-1, 1]")
    if matrix.shape != (_SIZE, _SIZE) or not np.isfinite(matrix).all():
        raise ValueError("Expected a finite (30, 30) coordination matrix")
    policy = np.linalg.solve(matrix, action.reshape(-1, _SIZE).T).T.reshape(action.shape)
    # Allow float32 matrix/action roundoff at faces, not a material projection.
    if not np.isfinite(policy).all() or np.any(np.abs(policy) > 1. + 1e-7):
        raise ValueError("Physical stance action is outside the coordination image")
    return np.clip(policy, -1., 1.)
