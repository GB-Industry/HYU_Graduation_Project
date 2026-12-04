#!/usr/bin/env python3
"""One C slab LH retraction on real Toe-v1 Warp, from a separate three-support reset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import mujoco as mj
import numpy as np

from probe_c_hand_motion import (HOLD_S, HOVER_SPEED, LARGE_MIN, MOTION_MIN, MOVE_LIMIT_S,
                                 PHASES, POSE_TOL, PROFILE, SETTLE_LIMIT_S, arm_mask,
                                 draft, fit_preload, position_motors)
from probe_large_body_motion import (CALM, CLEAR_M, ENTRY_S, EPOCHS, FEET, LABELS, LIMBS, ROM_TOL,
                                     MotorMap, Probe, reference_tick, smooth, speed, trace_digest)
from boulder_v1.motion_support import estimate_support_torques
from boulder_v1.support import FORCE_TOLERANCE, MAX_SLIP_SPEED, MIN_FOOT_LOAD, MIN_NORMAL_ALIGNMENT
from boulder_v1.unified_body import Variant
from boulder_v1.unified_contact import build_contact_model
from boulder_v1.unified_layouts import make_unified_layout
from boulder_v1.unified_native import ReleaseReason


LH, RH = 0, 1
ROOT = Path(__file__).resolve().parents[1]


def prepare(cm, foot_seat, deadline, report):
    # The historical IK pairs use stock boxes. Use that only as a coordinate
    # proposal; check the actual Toe-v1 colliders and fit on the Toe-v1 model.
    stock = Probe(Variant.DIRECTIONAL, "slab")
    q, p0, p1, screen = draft(stock, LH, .145, .035, "retract", np.array([.02, .08, .15]),
                              foot_seat, -.5, deadline)
    report["stock_kinematic_draft"] = dict(screen, model_sha256=stock.cm.model_sha256)
    m = cm.native
    for name in ("jnt_type", "jnt_qposadr", "jnt_dofadr", "jnt_axis", "jnt_range", "actuator_trnid"):
        if not np.array_equal(getattr(m, name), getattr(stock.cm.native, name)):
            raise ValueError(f"Stock draft and Toe-v1 {name} differ")
    if any(m.joint(j).name != stock.cm.native.joint(j).name for j in range(m.njnt)):
        raise ValueError("Stock draft and Toe-v1 joint names differ")
    pairs = np.column_stack((cm.collision_geoms[1:], cm.hold_geoms[cm.source[1:]]))
    expected = {frozenset(p) for p in pairs}
    d = mj.MjData(m)
    d.qpos[:] = q
    mj.mj_kinematics(m, d)
    mj.mj_collision(m, d)
    report["toe_reset_scratch_contacts"] = [dict(geoms=[m.geom(g).name for g in (c.geom1, c.geom2)],
                                                gap_m=float(c.dist)) for c in d.contact]
    found = {frozenset((c.geom1, c.geom2)) for c in d.contact}
    if found != expected or any(not -cm.rules.max_penetration_m < c.dist <= 0. for c in d.contact):
        raise ValueError("Toe-v1 scratch reset did not have exactly the three in-depth retained pairs")
    motors = MotorMap.from_model(m)
    holds = {LIMBS[i]: cm.hold_ids[cm.source[i]] for i in (RH, *FEET)}
    allocation = estimate_support_torques(m, cm.layout.scene, PROFILE, q, holds, allocation_mode="constrained",
                                          motor_reserve_fraction=.1, nominal_feet_fraction=.8)
    prior = np.asarray([allocation["torques_Nm"][n] for n in motors.names])
    ff, fit = fit_preload(SimpleNamespace(cm=cm, motors=motors), q, LH, prior, deadline)
    report.update(reset_qpos=q.tolist(), motor_prior_Nm=prior.tolist(), motor_feedforward_Nm=ff.tolist(),
                  scratch_preload_fit=fit)
    return q, p0, p1, ff, motors, pairs


def warp_owner(cm, pairs):
    import jax.numpy as jp
    from boulder_v1.unified_gpu import WarpContactEnv

    m = cm.native
    hand_site = int(cm.limb_sites[LH])
    hand_body = int(m.site_bodyid[hand_site])
    moving = np.asarray([m.body(int(b)).name in ("left_upper_arm", "left_forearm", "left_hand")
                         for b in m.geom_bodyid])
    src_dst = np.asarray([[cm.source[LH], cm.destinations[LH]]], dtype=np.int32)

    class AuditedOwner(WarpContactEnv):
        def measure(self, d, active_eq, qvel):
            e = super().measure(d, active_eq, qvel)
            p, w, adr, valid, _, _, _ = self._rows(d)
            g = jp.maximum(p.contact__geom, 0)
            present = jp.arange(len(w)) < p.nacon.reshape(-1)[0]
            a, b = jp.asarray(pairs).T
            at_pair = ((g[:, :1] == a) & (g[:, 1:] == b)) | ((g[:, 1:] == a) & (g[:, :1] == b))
            allowed = at_pair.any(axis=1)
            dim = p.contact__dim
            f = p.efc__force[w[:, None], jp.clip(adr[:, None] + jp.arange(4), 0, p.efc__force.shape[1]-1)]
            mu = p.contact__friction[:, :2]
            fn = jp.where(dim == 1, f[:, 0], f.sum(axis=1))
            ft = jp.where((dim == 3)[:, None], mu * (f[:, ::2] - f[:, 1::2]), 0.)
            loaded = valid & (jp.linalg.norm(jp.column_stack((fn, ft)), axis=1) > FORCE_TOLERANCE)

            # Same raw loaded-row test as the Native hand witness, using the
            # toe mesh for attribution and the anatomical frame for sole axes.
            normal = p.contact__frame[:, None, 0] * jp.where(g[:, 1:] == a[1:], 1., -1.)[..., None]
            point = p.contact__pos[:, None, :]
            v = self._velocity(d, qvel, w[:, None], self.body[a[1:]], self.body[b[1:]], point, point)
            slip = jp.linalg.norm(v - (v * normal).sum(axis=-1, keepdims=True) * normal, axis=-1)
            sole_up = d.geom_xmat[w[:, None], self.eff[2:]][..., :, 2]
            tread_up = jp.asarray(cm.foot_normals[cm.source[2:]])
            depth_ok = (p.contact__dist > -cm.rules.max_penetration_m) & (p.contact__dist <= 0.)
            pyramid_ok = (jp.abs(ft) / jp.maximum(mu, 1e-12)).sum(axis=1) <= fn + FORCE_TOLERANCE
            tread = (depth_ok & (dim == 3) & pyramid_ok)[:, None] & (
                jp.minimum((sole_up * normal).sum(-1), (tread_up * normal).sum(-1)) >= MIN_NORMAL_ALIGNMENT)
            feet = loaded[:, None] & at_pair[:, 1:]
            palm = d.site_xpos[:, hand_site]
            palm_v = self._velocity(d, qvel, jp.arange(self.nworld), hand_body, 0, palm, palm)
            # Owner box SAT is conservative at corners; manifold absence is independent.
            gap = self.gap(d, jp.asarray(src_dst), jp.array([LH, LH]))
            reduce_max = lambda value: jp.zeros((self.nworld, *value.shape[1:]), value.dtype).at[w].max(value)
            reduce_sum = lambda value: jp.zeros((self.nworld, *value.shape[1:]), value.dtype).at[w].add(value)
            outside = loaded & ~allowed
            offender = jp.full(self.nworld, len(w)).at[w].min(jp.where(outside, jp.arange(len(w)), len(w)))
            audit = dict(palm=palm, palm_v=palm_v, gap=gap,
                         raw_foot_N=reduce_sum(jp.where(feet & tread, fn[:, None], 0.)),
                         raw_slip=reduce_max(jp.where(feet, slip, 0.)),
                         bad_tread=reduce_sum((feet & ~tread).astype(jp.int32)) > 0,
                         arm_manifolds=reduce_sum((present & jp.asarray(moving)[g].any(1)).astype(jp.int32)),
                         outside_pair=jp.where((offender < len(w))[:, None], g[jp.minimum(offender, len(w)-1)], -1),
                         reset_bad_manifold=reduce_sum((present & (~allowed | ~depth_ok)).astype(jp.int32)) > 0,
                         pair_manifolds=reduce_sum((present[:, None] & at_pair).astype(jp.int32)))
            return e._replace(landing=audit)

    return AuditedOwner(cm, 1)


def articulation_issues(d, motors):
    q, v = d.qpos, d.qvel
    issues = []
    if not (np.isfinite(q).all() and np.isfinite(v).all()):
        issues.append("nonfinite articulation")
    outside = (q[motors.qadr] < motors.limits[:, 0] - ROM_TOL) | (q[motors.qadr] > motors.limits[:, 1] + ROM_TOL)
    issues.extend(f"{n}:ROM" for n, bad in zip(motors.names, outside) if bad)
    return issues


def run(cm, prepared, ramp, report, rows):
    import jax

    q, p0, p1, ff, motors, pairs = prepared
    m = cm.native
    owner = warp_owner(cm, pairs)
    report.update(backend="mjx-warp", contract=owner.contract, device=str(jax.devices()[0]))
    dt = owner.dt
    s = owner.reset(q)
    state_fields = ("anchors", "active_eq", "stamina", "violation_s", "cooldown_s", "bad")
    data_fields = ("qpos", "qvel", "ctrl", "time", "eq_active", "qfrc_bias", "qfrc_applied", "xfrc_applied",
                   "qfrc_actuator", "subtree_com", "site_xpos")

    def fields(state):
        return {k: getattr(state, k)[0] for k in state_fields} | {k: getattr(state.data, k)[0] for k in data_fields}

    def view(sample):
        return SimpleNamespace(**sample)

    with jax.default_matmul_precision("highest"):
        reset_epoch = jax.jit(owner.measure)(s.data, s.active_eq, s.data.qvel)
    before, reset = jax.device_get((fields(s), reset_epoch))
    initial = view(before)
    audit = reset.landing
    report["warp_reset"] = dict(retained_manifolds=audit["pair_manifolds"][0].tolist(),
                               clearance_bound_m=audit["gap"][0].tolist())
    expected_zero = ("qvel", "ctrl", "time", "eq_active", "qfrc_applied", "xfrc_applied", "qfrc_actuator")
    if (initial.bad or reset.bad[0] or audit["reset_bad_manifold"][0] or audit["arm_manifolds"][0]
            or not (audit["pair_manifolds"][0] > 0).all() or not (audit["gap"][0] > CLEAR_M).all()
            or (initial.active_eq != -1).any() or any(np.any(before[k]) for k in expected_zero)
            or not np.array_equal(initial.qpos, q.astype(initial.qpos.dtype))
            or not np.array_equal(initial.anchors, m.eq_data.astype(initial.anchors.dtype))
            or articulation_issues(initial, motors)):
        report.update(status="warp_reset_rejected", reason="Bad solve, unclean geometry, or non-pristine reset")
        return

    qa, da = motors.qadr, motors.vadr
    probe = SimpleNamespace(motors=motors)
    arm = position_motors(probe, LH)
    stiffness = np.where(arm_mask(probe, LH), 1., 6.)
    base = q[qa].copy()
    ref, rate = base.copy(), np.zeros(m.nu)
    bias0 = initial.qfrc_bias[da].copy()
    scratch, jac = mj.MjData(m), np.empty((3, m.nv))
    site = int(cm.limb_sites[LH])
    target = np.asarray([[-1, cm.source[RH]]], dtype=np.int32)
    foot_idx = FEET, cm.source[2:]
    hand_pair = [cm.source[LH], cm.destinations[LH]]
    chord = p1 - p0
    axis = chord / np.linalg.norm(chord)
    phase, streak, dwell, best_dwell = "admit", 0, 0, 0
    start_tick = pos0 = None
    peak, projection_peak, work = 0., 0., 0.
    report["status"] = "swing_timeout"
    print(f"{report['device']}: Toe-v1 reset verified; testing RH capture and detached LH admission", flush=True)

    for tick in range(1, round((SETTLE_LIMIT_S + MOVE_LIMIT_S) / dt) + 1):
        pre = view(before)
        elapsed = 0. if start_tick is None else (tick - 1 - start_tick) * dt
        if phase == "swing" and elapsed >= ramp - 1e-12:
            phase = "dwell"
        aim = p0 + smooth(elapsed / ramp) * chord
        want = base.copy()
        if tick > 1:
            # Kinematics on the measured Warp coordinates for the Jacobian only.
            scratch.qpos[:] = pre.qpos
            mj.mj_kinematics(m, scratch)
            mj.mj_comPos(m, scratch)
            mj.mj_jacSite(m, scratch, jac, None, site)
            j = jac[:, da[arm]]
            inv = j.T @ np.linalg.inv(j @ j.T + 1e-5 * np.eye(3))
            delta = 2. * (inv @ (aim - pre.site_xpos[site])) + .15 * (np.eye(arm.sum()) - inv @ j) @ (
                base[arm] - pre.qpos[qa[arm]])
            want[arm] = pre.qpos[qa[arm]] + np.clip(delta, -.09, .09)
        ref, rate = reference_tick(ref, rate, want, motors.limits, dt)
        tau = ff + (pre.qfrc_bias[da] - bias0) + stiffness * motors.kp * (ref - pre.qpos[qa])
        tau -= np.sqrt(stiffness) * motors.kd * pre.qvel[da]
        ctrl = np.clip(tau / motors.gear, *m.actuator_ctrlrange.T).astype(np.float32)
        intent = np.array([[0, int(tick == 1)]], dtype=np.int32)
        s, r = owner.step(s, ctrl[None], intent, target)
        before, r = jax.device_get((fields(s), jax.tree.map(lambda x: x[0], r)))
        live = view(before)
        issues = {}
        def add(epoch, text):
            issues.setdefault(epoch, []).append(text)

        if live.bad or r.release_reason.any() or not np.array_equal(r.acquired, intent[0].astype(bool)):
            add("state", "bad Warp solve or unexpected grip decision")
        if live.qfrc_applied.any() or live.xfrc_applied.any() or live.qfrc_actuator[:6].any():
            add("state", "nonmotor actuation")
        if not np.array_equal(live.active_eq, [-1, cm.eq_lookup[RH, cm.source[RH]]]):
            add("state", "unexpected active equality")
        epoch_rows = []
        for name, e, d in zip(EPOCHS, (r.applied, r.endpoint, r.current), (pre, live, live)):
            a = e.landing
            for reason in articulation_issues(d, motors):
                add(name, reason)
            demand = np.maximum(np.linalg.norm(e.equality_world, axis=-1), np.linalg.norm(e.load_world, axis=-1))
            base_cap = cm.capacity[cm.source[:2]]
            cap = base_cap * np.minimum(live.stamina, np.maximum(0., pre.stamina -
                      dt * cm.rules.fatigue_rate * (demand / base_cap)**2))
            if e.hand_hold[RH] != target[0, RH] or not e.grip_valid[RH] or demand[RH] > cap[RH]:
                add(name, "RH:link/structure/capacity")
            if e.hand_hold[LH] >= 0:
                add(name, "LH:unexpected grip")
            slips = np.maximum(a["raw_slip"], e.contacts.slip_mps[foot_idx])
            support = e.foot_support[FEET-2, cm.source[2:]]
            for k, i in enumerate(FEET):
                if not support[k]:
                    add(name, f"{LABELS[i]}:owner support false")
                if a["bad_tread"][k] or not a["raw_foot_N"][k] > MIN_FOOT_LOAD:
                    add(name, f"{LABELS[i]}:raw tread/load")
                if not slips[k] <= MAX_SLIP_SPEED:
                    add(name, f"{LABELS[i]}:loaded slip")
            manifolds = e.manifold_count[LH, hand_pair]
            if not (a["gap"] > CLEAR_M).all() or manifolds.any() or a["arm_manifolds"]:
                add(name, "LH:clearance or moving arm manifold")
            if e.bad:
                add(name, "bad Warp solve")
            if (a["outside_pair"] >= 0).all():
                add(name, "forbidden load:" + "/".join(m.geom(int(g)).name for g in a["outside_pair"]))
            elif e.loaded_other:
                add(name, "forbidden load:unmatched pair")
            epoch_rows.append(dict(foot_support=support, foot_N=a["raw_foot_N"], foot_slip_mps=slips,
                foot_owner_N=e.contacts.normal_N[foot_idx], foot_owner_slip_mps=e.contacts.slip_mps[foot_idx],
                foot_bad_tread=a["bad_tread"], hand_hold=e.hand_hold, grip_valid=e.grip_valid,
                hand_demand_N=demand, hand_capacity_N=cap, hand_xyz_m=a["palm"], hand_velocity_mps=a["palm_v"],
                moving_gap_m=a["gap"], moving_manifold=manifolds, moving_arm_manifold_count=a["arm_manifolds"],
                speed=speed(d, motors)))
        data = {k: np.stack([e[k] for e in epoch_rows]) for k in epoch_rows[0]}
        errors = np.linalg.norm(data["hand_xyz_m"] - aim, axis=1)
        palm_speed = np.linalg.norm(data["hand_velocity_mps"], axis=1)
        ready = bool((data["speed"] <= CALM).all() and (palm_speed <= HOVER_SPEED).all()
                     and (errors <= POSE_TOL).all() and not live.violation_s.any())
        projected = np.zeros(3) if pos0 is None else (data["hand_xyz_m"] - pos0) @ axis
        work_tick = np.abs(live.qfrc_actuator[da] * pre.qvel[da]) * dt
        work += work_tick.sum()
        rows.append(dict(**data, time=live.time, epoch_time_s=np.array([pre.time, live.time, live.time]),
                         phase=PHASES.index(phase), clean=not issues, ready=ready, qpos=live.qpos, qvel=live.qvel,
                         ctrl=live.ctrl, eq_active=live.eq_active, active_eq=live.active_eq, anchors=live.anchors,
                         stamina=live.stamina,
                         violation_s=live.violation_s, cooldown_s=live.cooldown_s, ref_rad=ref.copy(),
                         rate_rad_s=rate.copy(), intent=intent[0], grip_target=target[0], eligible=r.eligible,
                         acquired=r.acquired, trial_reason=r.trial_reason, release_reason=r.release_reason,
                         goal_xyz_m=aim, goal_error_m=errors, motion_projection_m=projected, motor_work_abs_J=work_tick,
                         com_xyz_m=live.subtree_com[m.body("climber_root").id]))
        if issues:
            report.update(status="physical_guard_failure", failure=dict(tick=tick, phase=phase,
                time_s=float(live.time), issues=issues, acquired=r.acquired.tolist(), eligible=r.eligible.tolist(),
                trial_reason=[ReleaseReason(int(x)).name for x in r.trial_reason],
                release_reason=[ReleaseReason(int(x)).name for x in r.release_reason],
                epochs={k: {f: np.asarray(v).tolist() for f, v in e.items()} for k, e in zip(EPOCHS, epoch_rows)}))
            break
        report["last_guard_clean_s"] = float(live.time)
        if phase == "admit":
            streak = streak + 1 if ready else 0
            if streak >= round(ENTRY_S / dt):
                pos0 = data["hand_xyz_m"][2].copy()
                start_tick, phase = tick, "swing"
                report.update(reset_admitted=True, reset_admitted_s=float(live.time), admitted_hand_xyz_m=pos0.tolist())
                print(f"Admitted at {float(live.time):.3f} s", flush=True)
            elif tick >= round(SETTLE_LIMIT_S / dt):
                report.update(status="admission_timeout", ready_streak_s=streak * dt,
                              final_goal_error_m=errors.tolist(), final_palm_speed_mps=palm_speed.tolist())
                break
        else:
            peak = max(peak, float(np.linalg.norm(data["hand_xyz_m"][2] - pos0)))
            projection_peak = max(projection_peak, float(projected[2]))
            if phase == "dwell":
                dwell = dwell + 1 if ready and projected.min() >= MOTION_MIN else 0
                best_dwell = max(best_dwell, dwell)
                if dwell >= round(HOLD_S / dt):
                    minimum = min(float(row["motion_projection_m"].min()) for row in rows[-dwell:])
                    report.update(status="detached_swing_qualified", swing_qualified=True,
                                  decimetre_dwell=minimum >= LARGE_MIN, dwell_min_projection_m=minimum,
                                  swing_qualified_s=float(live.time), qualification_elapsed_s=(tick - start_tick) * dt)
                    break
            if tick - start_tick >= round(MOVE_LIMIT_S / dt):
                break
    report.update(peak_guard_clean_displacement_m=peak, peak_guard_clean_projection_m=projection_peak,
                  longest_eligible_dwell_s=best_dwell * dt, work_abs_J=float(work))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="fresh directory under outputs/")
    parser.add_argument("--prepare-only", action="store_true", help="CPU scratch only; never instantiate Warp")
    parser.add_argument("--foot-seat-m", type=float, default=.0004)
    parser.add_argument("--ramp-s", type=float, default=2.2)
    args = parser.parse_args()
    if not (0. < args.foot_seat_m <= .0008 and .8 <= args.ramp_s <= MOVE_LIMIT_S - HOLD_S):
        parser.error("Foot seat must be in (0, 0.8] mm and ramp in [0.8, 4.5] s")
    out = args.out.resolve()
    if not out.is_relative_to(ROOT / "outputs") or out == ROOT / "outputs":
        parser.error("--out must be a fresh child of outputs/")
    out.mkdir(parents=True, exist_ok=False)
    cm = build_contact_model(make_unified_layout("slab"), Variant.DIRECTIONAL, shoe="toe-v1")
    (out / "model.xml").write_text(cm.xml)
    report = dict(schema="c_goal_hand_warp_v1", backend=None, layout="slab", variant=cm.variant.value, shoe=cm.shoe,
                  direction="retract", hand="LH", model_sha256=cm.model_sha256, dt_s=cm.native.opt.timestep,
                  hand_source=cm.hold_ids[cm.source[LH]], hand_destination=cm.hold_ids[cm.destinations[LH]],
                  retained_supports=dict(zip(LABELS[1:], [cm.hold_ids[h] for h in cm.source[1:]])),
                  epochs=EPOCHS, phases=PHASES, ramp_s=args.ramp_s, foot_seat_m=args.foot_seat_m,
                  entry_s=ENTRY_S, motion_min_m=MOTION_MIN, decimetre_min_m=LARGE_MIN, dwell_s=HOLD_S,
                  threshold=dict(slip_mps=MAX_SLIP_SPEED, load_N=MIN_FOOT_LOAD, penetration_m=cm.rules.max_penetration_m,
                                 normal_dot=MIN_NORMAL_ALIGNMENT, clearance_m=CLEAR_M, calm=CALM.tolist(),
                                 goal_error_m=POSE_TOL, palm_speed_mps=HOVER_SPEED, rom_tol_rad=ROM_TOL),
                  reset_admitted=False, swing_qualified=False, decimetre_dwell=False,
                  continuous_release_attempted=False, destination_capture_commanded=False, transfer_qualified=False)
    rows = []
    try:
        prepared = prepare(cm, args.foot_seat_m, monotonic() + 22., report)
    except (ValueError, RuntimeError, TimeoutError, np.linalg.LinAlgError) as exc:
        report.update(status="preparation_blocked", reason=str(exc))
    else:
        report["actuator_order"] = list(prepared[4].names)
        report["status"] = "prepared_only_not_admitted"
        if not args.prepare_only:
            try:
                run(cm, prepared, args.ramp_s, report, rows)
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                report.update(status="operational_abort", reason=str(exc))
    if rows:
        arrays = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
        arrays.update(target_geom=np.asarray(cm.hold_geoms[cm.destinations[LH]]),
                      peak_support_slip_mps=np.maximum.accumulate(arrays["foot_slip_mps"].max(axis=(1, 2))))
        np.savez_compressed(out / "unified-trace.npz", **arrays)
        report.update(trace="unified-trace.npz", trace_sha256=trace_digest(arrays))
        nice = arrays["clean"]
        if nice.any():
            report.update(clean_peak_foot_slip_mps=arrays["foot_slip_mps"][nice].max(axis=(0, 1)).tolist(),
                          clean_min_gap_bound_m=arrays["moving_gap_m"][nice].min(axis=(0, 1)).tolist())
    report["steps"] = len(rows)
    # A bad solve can contain NaN/Inf. Keep it in the numeric trace, not as invalid JSON.
    def finite_json(value):
        if isinstance(value, dict):
            return {k: finite_json(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [finite_json(v) for v in value]
        return None if isinstance(value, float) and not np.isfinite(value) else value

    (out / "report.json").write_text(json.dumps(finite_json(report), indent=2, allow_nan=False) + "\n")
    print(f"{report['status']}: {out / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
