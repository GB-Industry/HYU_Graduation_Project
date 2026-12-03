#!/usr/bin/env python3
"""Guarded CUDA Warp comparison of the planned C active toe commands (no training)."""
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jp
import numpy as np

if __package__:
    from . import probe_c_active_toe as native
    from .probe_c_toe_warp_support import ROM_TOL, raw_current
else:
    import probe_c_active_toe as native
    from probe_c_toe_warp_support import ROM_TOL, raw_current

from boulder_v1.unified_gpu import WarpContactEnv


ROOT = Path(__file__).resolve().parents[1]
toe = native.toe
CASES = ("passive", "ankle-9", "sync-9")
PRELOADS = {
    "nominal": {},
    "rf-plantar-2": {"right_ankle_pitch": -2.},
    "rf-dorsi-2": {"right_ankle_pitch": 2.},
}
FEET = (2, 3)


class ObservedWarp(WarpContactEnv):
    """Attach read-only diagnostics at the production owner's actual solve epochs."""

    def measure(self, d, active_eq, qvel):
        e = super().measure(d, active_eq, qvel)
        cm, m = self.cm, self.cm.native
        p, w, adr, valid, sign, match, other = self._rows(d)
        collider, box = self.colliders[2:], self.eff[2:]
        hold = self.holds[cm.source[2:]]
        geom = p.contact__geom
        frame, point = p.contact__frame, p.contact__pos
        dim = p.contact__dim
        ix = jp.clip(adr[:, None] + jp.arange(4), 0, p.efc__force.shape[1] - 1)
        f = p.efc__force[w[:, None], ix]
        fn = jp.where(dim == 1, f[:, 0], f.sum(axis=1))
        mu = p.contact__friction[:, :2]
        ft = jp.where((dim == 3)[:, None], mu * (f[:, ::2] - f[:, 1::2]), 0.)
        loaded = valid & (jp.linalg.norm(jp.column_stack((fn, ft)), axis=1) > toe.FORCE_TOLERANCE)
        source_row = match & (other == self.holds[cm.source])
        outside = loaded & ~source_row.any(axis=1)
        # Save one offending pair per epoch, including pairs not represented in owner aggregates.
        offender = jp.where(outside.any(), geom[outside.argmax()], -1)
        positive = valid[:, None] & source_row[:, 2:] & (fn[:, None] > 0.)
        significant = positive & (fn[:, None] > toe.FORCE_TOLERANCE)
        rot, center = d.geom_xmat[0, box], d.geom_xpos[0, box]
        local = jp.einsum("cfi,fij->cfj", point[:, None] - center, rot)
        bands = jp.stack((jp.ones_like(significant), local[..., 1] >= toe.TOE_Y_M,
                          local[..., 1] <= -toe.TOE_Y_M), axis=-1)
        counts = significant[..., None] & bands
        normal = sign[:, 2:, None] * frame[:, 0, None]
        wrench = sign[:, 2:, None] * (fn[:, None] * frame[:, 0] + jp.einsum("ci,cij->cj", ft, frame[:, 1:]))[:, None]
        velocity = self._velocity(d, qvel, w[:, None], self.body[collider], self.body[hold], point[:, None], point[:, None])
        slip = jp.linalg.norm(velocity - jp.sum(velocity * normal, axis=-1, keepdims=True) * normal, axis=-1)
        ankles = np.array([m.joint(f"{side}_ankle_pitch").id for side in toe.SIDES])
        arm = point[:, None] - d.xanchor[0, ankles]
        axis = d.xaxis[0, ankles]
        moment = jp.where(significant[..., None], jp.cross(arm, wrench), 0.).sum(axis=0)
        normal_moment = jp.where(significant[..., None], jp.cross(arm, fn[:, None, None] * normal), 0.).sum(axis=0)
        tread_n = jp.asarray(cm.foot_normals[cm.source[2:]])
        tread_top = d.geom_xpos[0, hold] + tread_n * jp.asarray(m.geom_size[cm.hold_geoms[cm.source[2:]], 2, None])
        vertices = cm.foot_vertices_normalized * m.geom_size[cm.limb_geoms[2:], None, :]
        heel = jp.einsum("fvj,fij->fvi", jp.asarray(vertices), rot) + center[:, None] - tread_top[:, None]
        heel = jp.where(vertices[..., 1] <= -toe.TOE_Y_M, jp.sum(heel * tread_n[:, None], axis=-1), jp.inf).min(axis=1)
        tau = d.qfrc_actuator[0]
        motors = toe.MotorMap.from_model(m)
        return e._replace(landing=dict(
            offender=offender, com_world_m=d.subtree_com[0, m.body("climber_root").id],
            foot_load_N=jp.where(counts, fn[:, None, None], 0.).sum(axis=0), foot_loaded_count=counts.sum(axis=0),
            foot_heel_m=heel, foot_slip_mps=jp.where(positive, slip, 0.).max(axis=0),
            foot_nose_down_deg=jp.rad2deg(jp.arcsin(jp.clip(-jp.sum(rot[:, :, 1] * tread_n, axis=1), -1., 1.))),
            foot_toe_point_world_m=center + rot @ jp.asarray(toe.TOE_POINT),
            foot_force_world_N=jp.where(significant[..., None], wrench, 0.).sum(axis=0),
            contact_moment_about_ankle_world_Nm=moment, contact_ankle_pitch_Nm=(moment * axis).sum(axis=1),
            contact_normal_ankle_pitch_Nm=(normal_moment * axis).sum(axis=1),
            motor_torque_Nm=tau[motors.vadr], motor_velocity_radps=qvel[0, motors.vadr],
            root_motor_force=tau[:6], applied_force=jp.maximum(jp.abs(d.qfrc_applied).max(), jp.abs(d.xfrc_applied).max())))


def state_fields(s):
    return {**{k: getattr(s.data, k)[0] for k in ("time", "qpos", "qvel", "ctrl", "eq_active")},
            **{k: getattr(s, k)[0] for k in ("anchors", "active_eq", "stamina", "violation_s", "cooldown_s", "bad")}}


def assess(cm, motors, phases, pre, state, step, k, pairs):
    epochs = [getattr(step, name) for name in native.EPOCHS]
    proxy = {}
    for name, e in zip(native.EPOCHS, epochs):
        loaded = np.argwhere((np.linalg.norm(e.collision_world[0], axis=-1) > toe.FORCE_TOLERANCE)
                             | (e.contacts.normal_N[0] > toe.FORCE_TOLERANCE))
        pairs_now = {frozenset((cm.collision_geoms[i], cm.hold_geoms[h])) for i, h in loaded}
        if e.landing["offender"][0] >= 0:
            pairs_now.add(frozenset(e.landing["offender"]))
        proxy[name] = SimpleNamespace(hand_hold=e.hand_hold[0], grip_valid=e.grip_valid[0], foot_support=e.foot_support[0],
                                     contacts=SimpleNamespace(slip_mps=e.contacts.slip_mps[0]), loaded_pairs=pairs_now)
    current = epochs[-1].landing
    data = SimpleNamespace(**state, qfrc_applied=np.atleast_1d(current["applied_force"]),
                           xfrc_applied=np.zeros(1), qfrc_actuator=current["root_motor_force"])
    issues = toe.guard(SimpleNamespace(data=data, model=cm.native),
                       SimpleNamespace(**proxy, release_reason=step.release_reason[0]), motors,
                       dict(enumerate(cm.source)), pairs)
    for name, e in zip(native.EPOCHS, epochs):
        if e.bad[0]:
            issues.setdefault(name, []).append("bad_warp_solve")
        if e.loaded_other[0]:
            issues.setdefault(name, []).append("unexpected_load:unmatched_pair")
        if e.landing["applied_force"] or e.landing["root_motor_force"].any():
            issues.setdefault(name, []).append("nonmotor_actuation")
        for i, label in enumerate(("LF", "RF")):
            if e.landing["foot_slip_mps"][i] > toe.MAX_SLIP_SPEED and f"{label}:slip" not in issues.get(name, ()):
                issues.setdefault(name, []).append(f"{label}:slip")
    if state["bad"]:
        issues.setdefault("state", []).append("bad_warp_state")
    if k == 0 and not step.acquired[0].all():
        issues["capture"] = [toe.ReleaseReason(int(r)).name for r in step.trial_reason[0]]
    quiet = ((np.maximum(toe.speed(SimpleNamespace(**pre), motors), toe.speed(data, motors)) <= toe.CALM).all()
             and not state["violation_s"].any())
    return quiet, (None if not issues else dict(tick=k+1, time_s=(k+1)*float(cm.native.opt.timestep),
                                               phase=native.PHASES[phases[k]], issues=issues))


def frame(cm, motors, pre, now, epochs, phase, clean, saturated, step=None):
    a = {key: np.stack([e.landing[key] for e in epochs]) for key in epochs[0].landing}
    load = a.pop("foot_load_N")
    a["foot_normal_N"], a["foot_toe_N"], a["foot_heel_N"] = load.transpose(2, 0, 1)
    a["foot_toe_fraction"] = np.divide(load[..., 1], load[..., 0], out=np.zeros_like(load[..., 0]), where=load[..., 0] > 0.)
    tread_n = cm.foot_normals[cm.source[2:]]
    a["foot_tread_normal_N"] = np.einsum("efj,fj->ef", a["foot_force_world_N"], tread_n)
    a["foot_shear_N"] = np.linalg.norm(a["foot_force_world_N"] - a["foot_tread_normal_N"][..., None] * tread_n, axis=-1)
    for key in ("normal_N", "slip_mps", "regions_N", "count"):
        a[f"owner_foot_{key}"] = np.stack([getattr(e.contacts, key)[0, FEET, cm.source[2:]] for e in epochs])
    a["owner_foot_forefoot_N"] = np.stack([e.contacts.forefoot_N[0, FEET, cm.source[2:]] for e in epochs])
    a["foot_support"] = np.stack([e.foot_support[0, (0, 1), cm.source[2:]] for e in epochs])
    a["motor_power_W"] = a["motor_torque_Nm"] * a["motor_velocity_radps"]
    q, q0 = now["qpos"][motors.qadr], pre["qpos"][motors.qadr]
    a["motor_angle_rad"] = np.stack((q0, q, q))
    a["motor_work_J"] = a["motor_torque_Nm"][0] * (q - q0)
    a["hand_on_hold_N"] = np.stack([e.load_world[0] for e in epochs])
    a["hand_hold"] = np.stack([e.hand_hold[0] for e in epochs])
    a["grip_valid"] = np.stack([e.grip_valid[0] for e in epochs])
    a["equality_force_world_N"] = np.stack([e.equality_world[0] for e in epochs])
    return dict(**now, **a, phase=phase, clean=clean, is_reset=step is None, ctrl_saturated=saturated,
                acquired=np.zeros(2, bool) if step is None else step.acquired[0],
                trial_reason=np.zeros(2, int) if step is None else step.trial_reason[0],
                release_reason=np.zeros(2, int) if step is None else step.release_reason[0],
                epoch_time_s=np.array([pre["time"], now["time"], now["time"]]),
                force_world_N=np.vstack((-a["hand_on_hold_N"][-1], a["foot_force_world_N"][-1])),
                rf_toe_load_fraction=a["foot_toe_fraction"][-1, 1], foot_bands_N=a["owner_foot_regions_N"][-1])


def run(owner, pose, ff, ik, preload, out):
    cm, dt = owner.cm, owner.dt
    m = cm.native
    motors = toe.MotorMap.from_model(m)
    rest, calm_min = round(toe.REST_S / dt), round(toe.WINDOW / dt)
    offset = np.zeros(m.nu)
    for name, torque in PRELOADS[preload].items():
        offset[motors.names.index(name)] = torque
    tapes = {name: native.command_tape(cm, pose, ff + offset, native.CASES[name]) for name in CASES}
    for tape in tapes.values():
        for key in native.TAPE_FIELDS:
            np.testing.assert_array_equal(tape[key][:rest], tapes["passive"][key][:rest])
    pair_ids = list(zip(cm.collision_geoms, cm.hold_geoms[cm.source]))
    pairs = set(map(frozenset, pair_ids))
    pair_names = [tuple(m.geom(int(g)).name for g in pair) for pair in pair_ids]
    allowed_names = set(map(frozenset, pair_names))
    s = owner.reset(pose)  # One cold, detached start per preload; no state writes or restores.
    state = jax.device_get(state_fields(s))
    preflight = toe.inspect_pose_geometry(m, state["qpos"].astype(float), pair_names)
    rejected = [v.geoms for v in preflight.violations if v.classification != "UNCERTIFIED"]
    rows, _ = raw_current(cm, s.data)
    bad_rows = [r for r in rows if r["separation_m"] <= -cm.rules.max_penetration_m or
                (r["separation_m"] < -1e-6 and frozenset(r["pair"]) not in allowed_names)]
    with jax.default_matmul_precision("highest"):
        e = jax.device_get(jax.jit(owner.measure)(s.data, s.active_eq, s.data.qvel))
    np.testing.assert_array_equal(state["qpos"], pose.astype(np.float32))
    np.testing.assert_array_equal(state["anchors"], m.eq_data.astype(np.float32))
    if (any(state[k].any() for k in ("time", "qvel", "ctrl", "eq_active")) or (state["active_eq"] != -1).any()
            or e.landing["root_motor_force"].any() or e.landing["motor_torque_Nm"].any() or e.landing["applied_force"]):
        raise RuntimeError("Reset not cold, motor-free and detached")
    prefix = [frame(cm, motors, state, state, (e,)*3, 0, False, np.zeros(m.nu, bool))]
    report = dict(contract=owner.contract, device=str(jax.devices()[0]), warp=version("warp-lang"),
                  pointed_ik=ik, planned_cases=list(CASES), source_geometry=dict(zip(("LH", "RH", "LF", "RF"), pair_names)),
                  reference_provenance="probe_c_active_toe.command_tape; PD from live CUDA Warp state",
                  chronology="frame 0 cold reset; frame k includes applied, endpoint and current of executed tick k",
                  preload_Nm=PRELOADS[preload], epochs=native.EPOCHS, phases=native.PHASES,
                  limits=dict(settle_s=toe.REST_S, calm_dwell_s=toe.WINDOW, calm=toe.CALM.tolist(),
                              slip_mps=toe.MAX_SLIP_SPEED, min_foot_support_N=native.MIN_FOOT_LOAD,
                              post_s=native.POST_S, hold_s=native.HOLD_S, toe_band_y_m=toe.TOE_Y_M,
                              rom_tol_rad=ROM_TOL, penetration_m=cm.rules.max_penetration_m),
                  preflight=dict(classification=preflight.classification, reason=preflight.reason,
                                 pair_counts=dict(preflight.pair_counts), rejected_pairs=rejected, bad_rows=bad_rows,
                                 reset_rows=rows), cases={})

    def advance(s, state, tape, frames, start, stop):
        calm = best = 0
        for k in range(start, stop):
            ref = tape["reference_rad"][k]
            if not np.isfinite(ref).all() or ((ref < motors.limits[:, 0]) | (ref > motors.limits[:, 1])).any():
                return s, state, calm, best, dict(status="reference_ROM", next_tick=k+1)
            q, v = state["qpos"][motors.qadr], state["qvel"][motors.vadr]
            raw = (tape["feedforward_Nm"][k] + motors.kp * (ref - q) - motors.kd * v) / motors.gear
            ctrl = np.clip(raw, *m.actuator_ctrlrange.T)
            new, r = owner.step(s, ctrl[None].astype(np.float32), tape["intent"][k:k+1], tape["target"][k:k+1])
            now, r = jax.device_get((state_fields(new), r))
            quiet, fail = assess(cm, motors, tape["phase"], state, now, r, k, pairs)
            frames.append(frame(cm, motors, state, now, (r.applied, r.endpoint, r.current), tape["phase"][k],
                                not fail, raw != ctrl, r))
            s, state = new, now
            if fail:
                fail["warp_clock_s"] = float(now["time"])
                return s, state, calm, best, dict(status="guard_stop", failure=fail)
            calm = calm + 1 if quiet else 0
            best = max(calm, best)
        return s, state, calm, best, dict(status="complete")

    calm = best = 0
    if (state["bad"] or e.bad[0] or rejected or bad_rows or
            (not preflight.feasible and preflight.reason != "Unsupported signed-distance geometry combination")):
        result = dict(status="reset_preflight_stop")
    else:
        s, state, calm, best, result = advance(s, state, tapes["passive"], prefix, 0, rest)
        if result["status"] == "complete" and calm < calm_min:
            result = dict(status="settle_dwell_blocked")
    admitted = result["status"] == "complete"
    report["settle"] = dict(result, qualified=admitted, steps=len(prefix)-1,
                            longest_clean_calm_s=best*dt, terminal_clean_calm_s=calm*dt)
    passive = None
    for name, tape in tapes.items():
        frames = prefix.copy()
        finish = result.copy()
        if admitted:
            # JAX state is immutable. Each command starts from the exact same guarded settle state.
            _, _, _, _, finish = advance(s, state, tape, frames, rest, len(tape["phase"]))
        a = {key: np.asarray([f[key] for f in frames]) for key in frames[0]}
        a["epoch"] = np.array(native.EPOCHS)
        a["tick_time_s"] = np.arange(len(frames)) * dt
        a["motor_joint_names"] = np.array(motors.names)
        a["root_displacement_m"] = a["qpos"][:, :3] - a["qpos"][0, :3]
        a["com_displacement_m"] = a["com_world_m"][:, -1] - a["com_world_m"][0, -1]
        a["peak_support_slip_mps"] = np.maximum.accumulate(a["foot_slip_mps"].max(axis=(1, 2)))
        # Reuse the Native descriptive final-dwell scorer, not the Native physics or motor playback.
        scoring = {**a, "time": a["tick_time_s"]}
        if name == "passive":
            passive = scoring
        matched = native.compare(scoring, passive, native.CASES[name], dt)
        clean = np.flatnonzero(a["clean"])
        n = len(frames) - 1
        path = out / name
        path.mkdir()
        (path / "model.xml").write_text(cm.xml)
        np.savez_compressed(path / "unified-trace.npz", **a)
        np.savez_compressed(path / "command-tape.npz", schema="c-active-toe-warp-v1", model_sha256=cm.model_sha256,
                            dt_s=dt, initial_qpos=a["qpos"][0], initial_qvel=a["qvel"][0],
                            joint_names=a["motor_joint_names"], qpos_adr=motors.qadr, dof_adr=motors.vadr,
                            kp=motors.kp, kd=motors.kd, gear=motors.gear, ctrlrange=m.actuator_ctrlrange, source=cm.source,
                            executed_ctrl=a["ctrl"][1:], executed_clean=a["clean"][1:],
                            control_time_s=a["time"][:-1], endpoint_time_s=a["time"][1:], **tape)
        report["cases"][name] = dict(finish, steps=n, terminal_s=n*dt, warp_clock_s=float(a["time"][-1]),
            last_clean_s=float(clean[-1]*dt) if clean.size else None,
            matched_clean_post_settle_s=None if matched is None else matched["clean_comparison_through_s"] - rest*dt,
            matched=matched,
            terminal_owner_slip_mps=a["owner_foot_slip_mps"][-1].tolist(), terminal_positive_row_slip_mps=a["foot_slip_mps"][-1].tolist(),
            terminal_foot_normal_N=a["foot_normal_N"][-1].tolist(), terminal_foot_support=a["foot_support"][-1].tolist(),
            terminal_rf_heel_m=a["foot_heel_m"][-1, :, 1].tolist(), terminal_rf_toe_fraction=a["foot_toe_fraction"][-1, :, 1].tolist(),
            peak_abs_root_actuation=float(np.abs(a["root_motor_force"]).max()), peak_abs_external_force=float(a["applied_force"].max()),
            clipped_ticks=int(a["ctrl_saturated"].any(axis=1).sum()))
        (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(f"{preload}/{name}: {finish['status']} at tick {n}, settle={admitted}, "
              f"matched clean through {None if matched is None else matched['clean_comparison_through_s']}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="new directory under outputs/")
    p.add_argument("--preload", choices=PRELOADS, action="append", help="repeatable; default nominal only")
    args = p.parse_args()
    out = args.out.resolve()
    ignored = ROOT / "outputs"
    if out == ignored or not out.is_relative_to(ignored):
        p.error("--out must be beneath outputs/")
    for key in ("WARP_CACHE_PATH", "JAX_COMPILATION_CACHE_DIR"):
        if key not in os.environ or not Path(os.environ[key]).resolve().is_relative_to(ignored):
            p.error(f"set {key} to an isolated directory under outputs/")
    if jax.default_backend() != "gpu":
        p.error("CUDA Warp is required")
    out.mkdir()
    cm, pose, ff, ik = native.pointed_setup()
    print(f"{jax.devices()[0]}: {cm.model_sha256}", flush=True)
    owner = ObservedWarp(cm, 1)
    for name in dict.fromkeys(args.preload or ["nominal"]):
        case_out = out / name
        case_out.mkdir()
        run(owner, pose, ff, ik, name, case_out)


if __name__ == "__main__":
    main()
