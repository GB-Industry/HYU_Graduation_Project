#!/usr/bin/env python3
"""Probe runtime per-world CONNECT anchors and force signs in jitted MJX Warp."""

import argparse
from importlib.metadata import version

import jax
import jax.numpy as jp
import mujoco
from mujoco import mjx
from mujoco.mjx.warp.types import GraphMode
import numpy as np


XML = """
<mujoco>
  <option gravity="0 0 0" integrator="implicitfast" jacobian="auto"/>
  <default>
    <geom contype="0" conaffinity="0"/>
    <equality active="false" solref="0.04 1" solimp="0.99 0.99 0.001"/>
  </default>
  <worldbody>
    <body name="a" quat="0.9238795 0 0 0.3826834">
      <freejoint/>
      <geom type="sphere" size="0.1" mass="1"/>
      <site name="sa" pos="0.08 0.03 0.02"/>
    </body>
    <body name="b" pos="0.3 0 0" quat="0.9659258 0.258819 0 0">
      <freejoint/>
      <geom type="sphere" size="0.1" mass="2"/>
      <site name="sb" pos="-0.22 0.06 0.02"/>
    </body>
  </worldbody>
  <equality>
    <connect name="pair" body1="a" body2="b" anchor="0.08 0.03 0.02"/>
    <connect name="wall" body1="a" anchor="0.02 -0.08 0.03"/>
    <connect name="sites" site1="sa" site2="sb"/>
  </equality>
</mujoco>
"""


def measure(d, eqids):
    p = d._impl
    row = jp.arange(p.efc__force.shape[1])
    equality = (row < p.nefc[:, None]) & (p.efc__type == int(mujoco.mjtConstraint.mjCNSTR_EQUALITY))
    match = equality[:, None, :] & (p.efc__id[:, None, :] == eqids[None, :, None])
    count = match.sum(axis=-1)
    # Each CONNECT appends three contiguous world-XYZ rows; group order can vary.
    first = match.argmax(axis=-1)
    xyz = jp.minimum(first[..., None] + jp.arange(3), row.size - 1)
    world = jp.arange(p.nefc.shape[0])[:, None, None]
    valid = (count == 3)[:, :, None] & match[world, jp.arange(eqids.size)[None, :, None], xyz]
    pos = jp.where(valid, p.efc__pos[world, xyz], 0)
    force = jp.where(valid, p.efc__force[world, xyz], 0)
    # Dense Warp storage can pad the DOF dimension for tiled operations.
    jac = jp.where(valid[..., None], p.efc__J[world, xyz, :d.qvel.shape[-1]], 0)
    tau = jp.einsum("wekv,wek->wev", jac, force)
    return p.nefc, p.overflow, count, pos, force, jac, tau, d.qfrc_constraint, d.qpos, d.qvel


def check_native(model, eq_data, active, measured, operation):
    nefc, overflow, count, pos, force, jac, tau, qfrc, qpos, qvel = measured
    np.testing.assert_array_equal(count, 3 * active)
    np.testing.assert_array_equal(nefc, 3 * active.sum(axis=-1))
    assert not overflow.any()
    np.testing.assert_allclose(tau.sum(axis=1), qfrc, atol=2e-4, rtol=2e-5)
    d = mujoco.MjData(model)
    for w in range(len(active)):
        model.eq_data[:] = eq_data[w]
        mujoco.mj_resetData(model, d)
        d.eq_active[:] = active[w]
        operation(model, d)
        np.testing.assert_allclose(qpos[w], d.qpos, atol=2e-6, rtol=2e-5)
        np.testing.assert_allclose(qvel[w], d.qvel, atol=2e-5, rtol=2e-5)
        for eq in np.flatnonzero(active[w]):
            rows = (d.efc_type == int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)) & (d.efc_id == eq)
            np.testing.assert_allclose(force[w, eq], d.efc_force[rows], atol=2e-3, rtol=2e-4)
            ids = np.array([model.eq_obj1id[eq], model.eq_obj2id[eq]])
            if model.eq_objtype[eq] == mujoco.mjtObj.mjOBJ_SITE:
                points = d.site_xpos[ids]
                ids = model.site_bodyid[ids]
            else:
                anchors = eq_data[w, eq, :6].reshape(2, 3)
                points = d.xpos[ids] + (d.xmat[ids].reshape(2, 3, 3) @ anchors[..., None])[..., 0]
            np.testing.assert_allclose(pos[w, eq], points[0] - points[1], atol=2e-7)

            j1, j2 = np.zeros((2, 3, model.nv))
            mujoco.mj_jac(model, d, j1, None, points[0], ids[0])
            mujoco.mj_jac(model, d, j2, None, points[1], ids[1])
            np.testing.assert_allclose(jac[w, eq], j1 - j2, atol=2e-7)
            f = force[w, eq]
            np.testing.assert_allclose(tau[w, eq], j1.T @ f + j2.T @ (-f), atol=2e-4, rtol=2e-5)
            if eq == 0:
                np.testing.assert_allclose(tau[w, eq, :3], f, atol=2e-4)
                np.testing.assert_allclose(tau[w, eq, 6:9], -f, atol=2e-4)
        np.testing.assert_allclose(qfrc[w], d.qfrc_constraint, atol=2e-3, rtol=2e-4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-mode", choices=("WARP", "WARP_STAGED"), default="WARP")
    args = parser.parse_args()
    device = jax.devices("gpu")[0]
    print(device, {p: version(p) for p in ("mujoco", "mujoco-mjx", "warp-lang", "jax", "jaxlib")}, flush=True)

    native = mujoco.MjModel.from_xml_string(XML)
    reference = mujoco.MjModel.from_xml_string(XML)
    model = mjx.put_model(native, impl="warp", graph_mode=getattr(GraphMode, args.graph_mode), device=device)
    assert model.eq_data.shape == (native.neq, 11) and model.eq_data.dtype == jp.float32
    assert not model._impl.is_sparse
    active = np.eye(native.neq, dtype=bool)[[0, 0, 1, 2, 0]]
    active[-1] = False
    single = mjx.make_data(native, impl="warp", naconmax=4 * len(active), njmax=32, device=device)
    batch = jax.vmap(lambda _: single)(jp.arange(len(active))).replace(eq_active=jp.asarray(active))
    eqids = jp.arange(native.neq)
    base = np.asarray(model.eq_data)
    initial = np.broadcast_to(base, (len(active), *base.shape)).copy()
    initial[0, 0, :3] += (0.003, 0.004, 0.001)
    initial[:2, 0, 3:6] += [[0.02, 0, 0], [-0.02, 0, 0]]
    initial[2, 1, 3:6] += (0.01, 0.01, -0.01)
    updated = initial.copy()
    updated[0, 0, 3:6] -= (0.04, 0, 0)
    updated[3, 2, :6] += 10  # SITE connect must ignore these values.

    for physics, serial in ((mjx.forward, mujoco.mj_forward), (mjx.step, mujoco.mj_step)):
        # Map only the EQ rows and Data, not the entire model.
        batched = jax.vmap(lambda d, eq: physics(model.replace(eq_data=eq), d))
        run = jax.jit(lambda d, eq: measure(batched(d, eq), eqids))
        compiled = run.lower(batch, jp.asarray(initial)).compile()
        results = []
        for eq_data in (initial, updated):
            result = jax.device_get(compiled(batch, jp.asarray(eq_data)))
            check_native(reference, eq_data, active, result, serial)
            results.append(result[4])
        before, after = results
        assert before[0, 0, 0] > 0 > after[0, 0, 0]
        assert before[1, 0, 0] < 0
        np.testing.assert_allclose(before[1:], after[1:], atol=1e-6)
        print(f"{args.graph_mode} {physics.__name__}: body1 X force before/after (N), by world:")
        ids = np.argmax(active, axis=-1)
        print(np.stack((before[np.arange(len(active)), ids, 0], after[np.arange(len(active)), ids, 0]), axis=1))

    np.testing.assert_array_equal(model.eq_data, base)
    np.testing.assert_allclose(native.eq_data, base, atol=1e-7)
    print("PASS: independent runtime anchors, SITE ignored, and J^T force signs match native MuJoCo")


if __name__ == "__main__":
    main()
