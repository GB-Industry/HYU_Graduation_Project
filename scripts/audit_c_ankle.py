#!/usr/bin/env python3
"""Audit C ankles with Native CPU solves and local archives; JSON to stdout only."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from boulder_v1.runtime import IMPEDANCE_GAINS
from boulder_v1.unified_body import Variant
from boulder_v1.unified_contact import build_contact_model
from boulder_v1.unified_layouts import make_unified_layout
from boulder_v1.unified_native import NativeContactEnv
from probe_large_body_motion import MotorMap, guard


ANKLES = [f"{side}_ankle_{axis}" for side in ("left", "right") for axis in ("pitch", "roll")]
KP, KD = IMPEDANCE_GAINS["ankle"]
EPOCHS = ("applied", "endpoint", "current")


def read_report(folder):
    return json.loads((folder / "report.json").read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ankles(m):
    j = np.array([m.joint(name).id for name in ANKLES])
    u = np.array([m.actuator(f"act_{name}").id for name in ANKLES])
    np.testing.assert_array_equal(m.actuator_trnid[u, 0], j)
    return j, u, m.jnt_qposadr[j], m.jnt_dofadr[j]


def compiled(m):
    j, u, _, v = ankles(m)
    assert [m.joint(i).name for i in range(m.njnt) if "ankle" in m.joint(i).name] == ANKLES
    for field, ids, expected in (
        ("jnt_type", j, mj.mjtJoint.mjJNT_HINGE), ("jnt_limited", j, True),
        ("actuator_trntype", u, mj.mjtTrn.mjTRN_JOINT), ("actuator_dyntype", u, mj.mjtDyn.mjDYN_NONE),
        ("actuator_gaintype", u, mj.mjtGain.mjGAIN_FIXED), ("actuator_biastype", u, mj.mjtBias.mjBIAS_NONE),
        ("actuator_ctrllimited", u, True), ("actuator_forcelimited", u, False),
        ("jnt_actfrclimited", j, False),
    ):
        np.testing.assert_array_equal(getattr(m, field)[ids], expected)
    np.testing.assert_array_equal(m.actuator_gainprm[u, 0], 1.)
    np.testing.assert_array_equal(m.actuator_gear[u, 1:], 0.)
    return {name: dict(local_axis=m.jnt_axis[k].tolist(), range_deg=np.rad2deg(m.jnt_range[k]).tolist(),
                       anchor_local_m=m.jnt_pos[k].tolist(), gear=float(m.actuator_gear[a, 0]),
                       ctrlrange=m.actuator_ctrlrange[a].tolist(),
                       torque_bounds_Nm=(m.actuator_gear[a, 0] * m.actuator_ctrlrange[a]).tolist(),
                       passive_damping=float(m.dof_damping[d]), stiffness=float(m.jnt_stiffness[k]),
                       armature=float(m.dof_armature[d]), frictionloss=float(m.dof_frictionloss[d]))
            for name, k, a, d in zip(ANKLES, j, u, v)}


class MomentReplay(NativeContactEnv):
    def __init__(self, cm, pos, vel):
        self.samples = {}
        super().__init__(cm, pos, vel)

    def _measure(self, d, time_s, active_eq, qvel):
        epoch = super()._measure(d, time_s, active_eq, qvel)
        cm, m = self.contact_model, self.model
        joints, motors, _, dofs = ankles(m)
        shoe_ids, hold_ids = cm.collision_geoms[2:], cm.hold_geoms[cm.source[2:]]
        normal_load, net_shear = np.zeros(2), np.zeros(2)
        normal, shear, couple, gravity, virtual = (np.zeros(4) for _ in range(5))
        wrench, jac, ma = np.empty(6), np.empty((2, 3, m.nv)), np.empty(m.nv)
        for s, (shoe, hold) in enumerate(zip(shoe_ids, hold_ids)):
            take = slice(2*s, 2*s+2)
            j, v = joints[take], dofs[take]
            body = m.geom_bodyid[shoe]
            anchor, axis = d.xanchor[j], d.xaxis[j]
            # No distal child bodies: gravity projected on the two hinges comes from this COM only.
            assert not np.any(m.body_parentid == body)
            gravity[take] = np.einsum("ij,ij->i", axis, np.cross(d.xipos[body] - anchor,
                                                               m.body_mass[body] * m.opt.gravity))
            shear_world = np.zeros(3)
            for i, c in enumerate(d.contact):
                if {c.geom1, c.geom2} != {shoe, hold} or not self._assembled(d, i, c):
                    continue
                mj.mj_contactForce(m, d, i, wrench)
                if wrench[0] <= 0.:
                    continue
                frame = (1. if c.geom2 == shoe else -1.) * c.frame.reshape(3, 3)
                fn, ft, mc = wrench[0]*frame[0], wrench[1:3] @ frame[1:], wrench[3:] @ frame
                r = c.pos - anchor
                normal[take] += np.einsum("ij,ij->i", axis, np.cross(r, fn))
                shear[take] += np.einsum("ij,ij->i", axis, np.cross(r, ft))
                couple[take] += axis @ mc
                normal_load[s] += wrench[0]
                shear_world += ft
                mj.mj_jac(m, d, *jac, c.pos, body)
                virtual[take] += (fn+ft) @ jac[0][:, v] + mc @ jac[1][:, v]
            net_shear[s] = np.linalg.norm(shear_world)

        contact = normal + shear + couple
        assert not np.any(d.qfrc_applied) and not np.any(d.xfrc_applied) and not np.any(d.qfrc_actuator[:6])
        mj.mj_mulM(m, d, ma, d.qacc)
        passive = d.qfrc_passive[dofs]
        velocity_bias = d.qfrc_bias[dofs] + gravity
        other = d.qfrc_constraint[dofs] - contact
        required = ma[dofs] + velocity_bias - gravity - passive - other - contact
        actual = d.qfrc_actuator[dofs]
        np.testing.assert_allclose(contact, virtual, atol=1e-10, rtol=0.)
        np.testing.assert_allclose(actual, required, atol=1e-4, rtol=0.)
        np.testing.assert_allclose(actual, d.ctrl[motors]*m.actuator_gear[motors, 0], atol=1e-12, rtol=0.)
        np.testing.assert_allclose(passive, -m.dof_damping[dofs]*qvel[dofs], atol=1e-10, rtol=0.)
        self.samples[id(epoch)] = dict(time_s=time_s, normal_load_N=normal_load, net_row_shear_N=net_shear,
                                       normal_moment_Nm=normal, shear_moment_Nm=shear, couple_Nm=couple,
                                       contact_moment_Nm=contact, contact_only_required_Nm=-contact,
                                       gravity_force_Nm=gravity, velocity_bias_Nm=velocity_bias,
                                       inertia_Nm=ma[dofs], passive_Nm=passive, other_constraint_Nm=other,
                                       motor_required_Nm=required, motor_actual_Nm=actual, balance_error_Nm=required-actual,
                                       support=epoch.foot_support[np.arange(2), cm.source[2:]],
                                       slip_mm_s=1000*epoch.contacts.slip_mps[np.arange(2, 4), cm.source[2:]])
        return epoch


def pack(sample):
    return {k: np.asarray(v).tolist() for k, v in sample.items()}


def replay(cm, folder, case, ff):
    path = folder / case["trace"]
    assert sha(path.parent / "model.xml") == cm.model_sha256
    with np.load(path, allow_pickle=False) as tape:
        a = dict(tape)
    assert case["steps"] == len(a["time"]) - 1
    env = MomentReplay(cm, a["qpos"][0], a["qvel"][0])
    m = env.model
    _, u, q, v = ankles(m)
    cap = m.actuator_gear[u, 0]
    reset = env.samples[id(env.telemetry)]
    source = dict(enumerate(cm.source))
    allow = {frozenset(pair) for pair in zip(cm.collision_geoms, cm.hold_geoms[cm.source])}
    motors = MotorMap.from_model(m)
    history, peaks, clips = [], np.zeros(4), np.zeros(4, dtype=int)
    for i, ctrl in enumerate(a["ctrl"]):
        if i:
            env.samples.clear()
            tau = ff[u] + KP*(a["reference_rad"][i, u] - a["qpos"][i-1, q]) - KD*a["qvel"][i-1, v]
            np.testing.assert_allclose(ctrl[u], np.clip(tau/cap, -1., 1.), atol=1e-12, rtol=0.)
            clips += np.abs(tau) > cap
            receipt = env.step(ctrl, a["hand_intent"][i], cm.source[:2])
            assert bool(a["clean"][i]) == (not guard(env, receipt, motors, source, allow))
            epochs = [env.samples[id(getattr(receipt, e))] for e in EPOCHS]
            history.append(epochs)
            peaks = np.maximum(peaks, np.abs(epochs[0]["motor_actual_Nm"]))
        for k, value in dict(time=env.data.time, qpos=env.data.qpos, qvel=env.data.qvel,
                             ctrl=env.data.ctrl, anchors=m.eq_data, eq_active=env.data.eq_active).items():
            np.testing.assert_array_equal(value, a[k][i], err_msg=f"{path.parent.name} row {i}: {k}")

    for archived, replayed in [(case["reset"], reset)] + [
        (case[k][e], measured) for k, epochs in (("first_tick", history[0]), ("last_completed_tick", history[-1]))
        for e, measured in zip(EPOCHS, epochs)
    ]:
        np.testing.assert_array_equal(archived["time_s"], replayed["time_s"])
        np.testing.assert_allclose([f["raw_loaded_normal_N"] for f in archived["feet"]],
                                   replayed["normal_load_N"], atol=1e-6, rtol=0.)
        np.testing.assert_allclose([f["owner_slip_mps"]*1000 for f in archived["feet"]],
                                   replayed["slip_mm_s"], atol=1e-9, rtol=0.)
        np.testing.assert_array_equal([f["owner_support"] for f in archived["feet"]], replayed["support"])

    def snapshot(i):
        s = {e: pack(x) for e, x in zip(EPOCHS, history[i-1])}
        s.update(q_applied_deg=np.rad2deg(a["qpos"][i-1, q]).tolist(),
                 q_endpoint_deg=np.rad2deg(a["qpos"][i, q]).tolist(),
                 ref_deg=np.rad2deg(a["reference_rad"][i, u]).tolist())
        return s

    result = dict(tape_sha256=sha(path), intervals=len(history), status=case["status"], issues=case["issues"],
                  reset=pack(reset), first_tick=snapshot(1), terminal=snapshot(len(history)),
                  feedforward_Nm=ff[u].tolist(), peak_abs_motor_Nm=peaks.tolist(), clipped_intervals=clips.tolist(),
                  max_balance_error_Nm=float(np.max(np.abs([[s["balance_error_Nm"] for s in h] for h in history]))),
                  actual_min_deg=np.rad2deg(a["qpos"][:, q].min(axis=0)).tolist(),
                  actual_max_deg=np.rad2deg(a["qpos"][:, q].max(axis=0)).tolist())
    if case["status"] == "complete":
        endpoint = [h[1] for h in history if h[1]["time_s"] >= case["terminal_s"] - .5 - 1e-10]
        ranges = {}
        for key in ("normal_load_N", "contact_moment_Nm", "motor_actual_Nm", "inertia_Nm", "other_constraint_Nm"):
            x = np.asarray([s[key] for s in endpoint])
            ranges[key] = [x.min(axis=0).tolist(), x.max(axis=0).tolist()]
        result["last_half_second_endpoint_ranges"] = ranges
    return result


def tracking(outputs, baseline):
    folder = outputs / "c-motion-free"
    report = read_report(folder)
    path = folder / "model.xml"
    assert sha(path) == report["diagnostic_xml_sha256"]
    assert report["baseline_xml_sha256"] == baseline.model_sha256
    m = mj.MjModel.from_xml_path(str(path))
    assert compiled(m) == compiled(baseline.native)
    assert not m.opt.gravity.any() and not m.neq
    assert m.body_weldid[m.body("climber_root").id] == 0
    assert m.opt.disableflags & mj.mjtDisableBit.mjDSBL_CONTACT
    archived = {}
    with np.load(folder / "unified-trace.npz", allow_pickle=False) as a:
        for name in ANKLES:
            k = a["joint_names"].tolist().index(name)
            q, ref, tau = (a[key][:, k] for key in ("joint_angle_rad", "joint_ref_rad", "torque_Nm"))
            err = np.rad2deg(q-ref)
            archived[name] = dict(ref_span_deg=float(np.rad2deg(np.ptp(ref))),
                                  actual_span_deg=float(np.rad2deg(np.ptp(q))),
                                  rms_error_deg=float(np.sqrt(np.mean(err**2))),
                                  peak_error_deg=float(np.abs(err).max()), peak_motor_Nm=float(np.abs(tau).max()),
                                  clips=int(a["ctrl_saturated"][:, k].sum()))

    # Reuse the scratch XML, but excite one ankle hinge at a time, including roll.
    motor = MotorMap.from_model(m)
    dt = m.opt.timestep
    ramp, dwell = round(2.5/dt), round(.5/dt)
    loads = {}
    for name in ANKLES:
        k = motor.names.index(name)
        for target_deg in ((-35., 25.) if name.endswith("pitch") else (-20., 20.)):
            d = mj.MjData(m)
            rest = d.qpos[motor.qadr].copy()
            delta = np.deg2rad(target_deg) - rest[k]
            error, effort, clips = [], [], 0
            for i in range(1, ramp+dwell+1):
                t = min(i/ramp, 1.)
                ref = rest.copy()
                ref[k] += delta*t**3*(10. + t*(-15. + 6.*t))
                tau = motor.kp*(ref - d.qpos[motor.qadr]) - motor.kd*d.qvel[motor.vadr]
                d.ctrl[:] = np.clip(tau/motor.gear, *m.actuator_ctrlrange.T)
                clips += int(abs(tau[k]/motor.gear[k]) > 1.)
                mj.mj_step(m, d)
                assert not d.ncon and not d.qfrc_applied.any() and not d.xfrc_applied.any()
                angle = d.qpos[motor.qadr[k]]
                assert motor.limits[k, 0] <= angle <= motor.limits[k, 1]
                error.append(np.rad2deg(angle-ref[k]))
                effort.append(abs(d.qfrc_actuator[motor.vadr[k]]))
            loads[f"{name}/{target_deg:+g}"] = dict(final_angle_deg=float(np.rad2deg(angle)),
                                                    peak_error_deg=float(np.max(np.abs(error))),
                                                    peak_motor_Nm=float(max(effort)), clips=clips)
    return dict(archived=archived, fixed_base_single_hinge=loads)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    opts = parser.parse_args()
    folder = opts.outputs / "c-body-toe-yaw-final"
    report = read_report(folder)
    assert mj.__version__ == report["mujoco"]
    layout, variant = make_unified_layout(report["layout"]), Variant(report["variant"])
    stock = build_contact_model(layout, variant)
    toe = build_contact_model(layout, variant, shoe="toe-v1")
    assert stock.model_sha256 == report["stock_xml_sha256"] == sha(folder / "stock.xml")
    assert toe.model_sha256 == report["toe_xml_sha256"] == sha(folder / "toe-shoe.xml")
    inventory = compiled(stock.native)
    assert inventory == compiled(toe.native)
    result = dict(mujoco=mj.__version__, ankle_order=ANKLES, stock_sha256=stock.model_sha256,
                  toe_sha256=toe.model_sha256, compiled_ankles=inventory, kp=KP, kd=KD)
    for name in ("mesh_right_toe_anatomical", "mesh_right_toe_yaw_pivot"):
        result[name] = replay(toe, folder, report["cases"][name], np.asarray(report["nominal_ff_Nm"]))
    result["unloaded"] = tracking(opts.outputs, stock)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
