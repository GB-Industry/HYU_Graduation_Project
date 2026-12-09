"""Read actual MuJoCo contact rows into the shared C tread contract."""
from __future__ import annotations

import mujoco
import numpy as np

from .c_contact_acceptance import TreadKinematics, point_speeds
from .support import FORCE_TOLERANCE


_FRICTIONLESS = int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS)
_PYRAMIDAL = int(mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL)
_ELLIPTIC = int(mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC)


def measure_tread_kinematics(model: mujoco.MjModel, data: mujoco.MjData, shoe_geom: int,
                             tread_geoms, *, sole_geom: int | None = None,
                             preimpact: mujoco.MjData | None = None,
                             qvel: np.ndarray | None = None) -> TreadKinematics:
    """Measure one solve, with pair fields ordered by ``tread_geoms``.

    ``shoe_geom`` is the physical collider; ``sole_geom`` is its anatomical box
    (defaults to the collider). The unbatched sole pose is from ``data``. The
    manifold, row points/normals and raw positive normal load are also from
    ``data``, never from another solve. Touch means nonpositive row distance or
    positive normal load, whether or not the row qualifies as tread support.

    For endpoint/current rows pass pre-step ``preimpact`` data: the relative
    velocity field is evaluated at the new row points using the old Jacobian
    basis and old velocity. ``qvel`` overrides the velocity of that basis if
    supplied (e.g. the saved start velocity when reading an applied solve
    after ``mj_step``). Inputs are not modified or forwarded.
    """
    treads = tuple(tread_geoms)
    slots = {g: i for i, g in enumerate(treads)}
    if (not treads or len(slots) != len(treads) or shoe_geom in slots
            or not all(0 <= g < model.ngeom for g in (shoe_geom, *treads))):
        raise ValueError("Expected a shoe collider and distinct tread geoms")
    sole = shoe_geom if sole_geom is None else sole_geom
    if not 0 <= sole < model.ngeom or model.geom_type[sole] != mujoco.mjtGeom.mjGEOM_BOX:
        raise ValueError("Expected an anatomical sole box")

    basis = data if preimpact is None else preimpact
    velocity = basis.qvel if qvel is None else np.asarray(qvel)
    if velocity.shape != (model.nv,):
        raise ValueError("Expected one generalized velocity in model order")
    rotation = data.geom_xmat[sole].reshape(3, 3).copy()
    center = data.geom_xpos[sole] - model.geom_size[sole, 2] * rotation[:, 2]
    manifold, touching, invalid = np.zeros((3, len(treads)), dtype=bool)
    approach, tangent, load = np.zeros((3, len(treads)))
    jac_shoe, jac_tread = np.empty((2, 3, model.nv))
    wrench = np.empty(6)
    shoe_body = int(model.geom_bodyid[shoe_geom])

    for contact_id, contact in enumerate(data.contact):
        if contact.geom2 == shoe_geom:
            tread, sign = contact.geom1, 1.
        elif contact.geom1 == shoe_geom:
            tread, sign = contact.geom2, -1.
        else:
            continue
        if tread not in slots:
            continue
        i = slots[tread]
        manifold[i] = True
        normal = sign * contact.frame[:3]
        point, distance = contact.pos, contact.dist

        normal_force = 0.
        row = contact.efc_address
        if row >= 0:
            # An unassembled row (address -1) can still be a geometric touch.
            dim = contact.dim
            kind = (_FRICTIONLESS if dim == 1 else _PYRAMIDAL if mujoco.mj_isPyramidal(model)
                    else _ELLIPTIC)
            count = 2 * (dim - 1) if kind == _PYRAMIDAL else dim
            end = row + count
            if (dim in (1, 3, 4, 6) and end <= data.nefc
                    and np.all(data.efc_type[row:end] == kind)
                    and np.all(data.efc_id[row:end] == contact_id)):
                mujoco.mj_contactForce(model, data, contact_id, wrench)
                if np.isfinite(wrench).all() and wrench[0] >= -FORCE_TOLERANCE:
                    normal_force = max(0., wrench[0])
                else:
                    invalid[i] = True
            else:
                invalid[i] = True
        load[i] += normal_force
        touch = distance <= 0. or normal_force > 0.
        touching[i] |= touch

        if (not np.isfinite(distance) or not np.isfinite(point).all() or not np.isfinite(normal).all()
                or abs(np.linalg.norm(normal) - 1.) > .002):
            invalid[i] = True
            continue
        mujoco.mj_jac(model, basis, jac_shoe, None, point, shoe_body)
        mujoco.mj_jac(model, basis, jac_tread, None, point, int(model.geom_bodyid[tread]))
        relative = (jac_shoe - jac_tread) @ velocity
        closing, slip = point_speeds(np, relative, normal)
        if not np.isfinite([closing, slip]).all():
            invalid[i] = True
        elif touch:
            approach[i] = max(approach[i], closing)
            tangent[i] = max(tangent[i], slip)

    return TreadKinematics(manifold, touching, invalid, approach, tangent, center, rotation, load)
