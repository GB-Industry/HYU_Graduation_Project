#!/usr/bin/env python3
"""Replay the archived Native pointed rest on CUDA Warp, stopping at the first guard failure."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import jax
import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
if __package__:
    from .probe_large_body_motion import CALM, EPOCHS, LABELS, ROM_TOL, WINDOW, MotorMap, guard, speed
else:
    from probe_large_body_motion import CALM, EPOCHS, LABELS, ROM_TOL, WINDOW, MotorMap, guard, speed

from boulder_v1.geometry_preflight import inspect_pose_geometry
from boulder_v1.support import FORCE_TOLERANCE, MAX_SLIP_SPEED, MIN_FOOT_LOAD, MIN_NORMAL_ALIGNMENT
from boulder_v1.unified_body import Variant
from boulder_v1.unified_contact import build_contact_model
from boulder_v1.unified_gpu import WarpContactEnv
from boulder_v1.unified_layouts import make_unified_layout
from boulder_v1.unified_native import ReleaseReason


ARCHIVE = ROOT / "outputs/c-body-toe-yaw-final/mesh_right_toe_anatomical"
TOE_Y_M = .057  # Native probe's pointed-toe diagnostic, not the owner's region boundary.
REGIONS = ("toe", "heel", "medial", "lateral")
TICKS = 625


def raw_current(cm, d, world=0):
    """Read present rows only, reconstructing 1D and pyramidal 3D solved forces."""
    p = d._impl
    n, = np.asarray(p.nacon).reshape(-1)
    ix = np.flatnonzero(np.asarray(p.contact__worldid)[:n] == world)
    geom, dim, adr, dist, point, frame, mu = (
        np.asarray(getattr(p, f"contact__{field}"))[ix]
        for field in ("geom", "dim", "efc_address", "dist", "pos", "frame", "friction")
    )
    nefc = int(np.asarray(p.nefc)[world])
    efc_force = np.asarray(p.efc__force)[world]
    xyz, rot = np.asarray(d.geom_xpos)[world], np.asarray(d.geom_xmat)[world]
    cdof, qvel, com = (np.asarray(getattr(d, f))[world] for f in ("cdof", "qvel", "subtree_com"))
    m = cm.native
    source_pairs = [frozenset(pair) for pair in zip(cm.collision_geoms, cm.hold_geoms[cm.source])]
    rows, loaded = [], set()

    def point_velocity(geom_id, pt):
        body = int(m.geom_bodyid[geom_id])
        root = int(m.body_rootid[body])
        spatial = np.zeros(6, dtype=qvel.dtype)
        while body:
            mask = m.dof_bodyid == body
            spatial += qvel[mask] @ cdof[mask]
            body = int(m.body_parentid[body])
        return spatial[3:] + np.cross(spatial[:3], pt - com[root])

    for g, k, addr, gap, pt, basis, friction in zip(geom, dim, adr[:, 0], dist, point, frame, mu):
        pair = frozenset(map(int, g))
        width = {1: 1, 3: 4}.get(int(k), 0)
        assembled = bool(width > 0 and 0 <= addr <= nefc - width)
        f = efc_force[addr:addr + width] if assembled else np.zeros(width)
        fn = float(f.sum())
        ft = friction[:2] * (f[::2] - f[1::2]) if width == 4 else np.zeros(2)
        if np.linalg.norm(np.r_[fn, ft]) > FORCE_TOLERANCE:
            loaded.add(pair)
        row = dict(pair=[m.geom(int(gid)).name for gid in g], separation_m=float(gap),
                   assembled=assembled, normal_N=fn, tangent_N=ft.tolist())
        if pair in source_pairs[2:]:
            i = source_pairs.index(pair)
            box = cm.limb_geoms[i]
            point_box = (pt - xyz[box]) @ rot[box]
            normal = basis[0] * (1 if g[1] == cm.collision_geoms[i] else -1)
            v = point_velocity(g[0], pt) - point_velocity(g[1], pt)
            x, y, z = point_box / m.geom_size[box]
            medial = x if i == 2 else -x
            bands = np.array([y >= .6, y <= -.6, medial >= .6, medial <= -.6]) & (z <= -.8)
            row.update(limb=LABELS[i], point_box_m=point_box.tolist(), toe_57mm=bool(point_box[1] >= TOE_Y_M),
                       box_up_alignment=float(rot[box, :, 2] @ normal),
                       tread_alignment=float(cm.foot_normals[cm.source[i]] @ normal),
                       slip_mps=float(np.linalg.norm(v - (v @ normal) * normal)),
                       friction_pyramid_N=float(np.sum(np.abs(ft) / np.maximum(friction[:2], 1e-12))),
                       owner_bands_if_physical=np.asarray(REGIONS)[bands].tolist())
        rows.append(row)
    return rows, loaded


def foot_audit(cm, rows, epoch):
    feet = {}
    for i in (2, 3):
        name, h = LABELS[i], cm.source[i]
        loaded = [r for r in rows if r.get("limb") == name and r["normal_N"] > FORCE_TOLERANCE]
        total = sum(r["normal_N"] for r in loaded)
        toe = sum(r["normal_N"] for r in loaded if r["toe_57mm"])
        # Re-bin physical solver rows in the retained box frame, independently of the owner totals.
        physical = [r for r in rows if r.get("limb") == name and r["normal_N"] > 0.
                    and -cm.rules.max_penetration_m < r["separation_m"] <= 0.]
        normal = sum(r["normal_N"] for r in physical)
        eligible_load = sum(r["normal_N"] for r in physical if cm.stepable[h]
                            and min(r["box_up_alignment"], r["tread_alignment"]) >= MIN_NORMAL_ALIGNMENT
                            and r["friction_pyramid_N"] <= r["normal_N"] + FORCE_TOLERANCE)
        bands = np.array([sum(r["normal_N"] for r in physical if b in r["owner_bands_if_physical"]) for b in REGIONS])
        sample = epoch.contacts
        feet[name] = dict(raw_normal_N=total, raw_toe_57mm_share=toe / total if total else None,
                         physical_normal_N=normal, support_eligible_normal_N=eligible_load,
                         peak_positive_row_slip_mps=max((r["slip_mps"] for r in rows
                             if r.get("limb") == name and r["normal_N"] > 0.), default=0.),
                         rebinned_regions_N=bands.tolist(),
                         owner_agrees=bool(np.isclose(sample.normal_N[0, i, h], normal, atol=1e-5)
                                           and np.allclose(sample.regions_N[0, i, h], bands, atol=1e-5)))
    return feet


def epoch_report(cm, e):
    i, h = np.arange(4), cm.source
    return dict(grip_valid=e.grip_valid[0].tolist(), hand_hold=e.hand_hold[0].tolist(),
                equality_N=np.linalg.norm(e.equality_world[0], axis=-1).tolist(),
                support=e.foot_support[0, np.arange(2), h[2:]].tolist(),
                normal_N=e.contacts.normal_N[0, i, h].tolist(), manifold_count=e.manifold_count[0, i, h].tolist(),
                count=e.contacts.count[0, i, h].tolist(), slip_mps=e.contacts.slip_mps[0, i, h].tolist(),
                regions_N=e.contacts.regions_N[0, i, h].tolist(),
                local_pos_m=e.contacts.local_pos[0, i, h].tolist(), bad=bool(e.bad[0]),
                loaded_other=bool(e.loaded_other[0]))


def state_sample(s):
    d = s.data
    return jax.device_get(dict(qpos=d.qpos, qvel=d.qvel, ctrl=d.ctrl, time=d.time, anchors=s.anchors,
                               eq_active=d.eq_active, active_eq=s.active_eq, bad=s.bad, stamina=s.stamina,
                               violation_s=s.violation_s, cooldown_s=s.cooldown_s, support_s=s.support_s,
                               qfrc_applied=d.qfrc_applied, xfrc_applied=d.xfrc_applied,
                               qfrc_actuator=d.qfrc_actuator))


def compare_world(a, b):
    """Cross-replay differences in world 0; hand links and anchors must agree exactly."""
    force_fields = {"qfrc_actuator", "force_world", "normal_N", "tangent_N", "regions_N", "collision_world",
                    "equality_world", "load_world"}
    differences, outside = {}, []
    leaves, _ = jax.tree_util.tree_flatten_with_path(a)
    for (path, x), y in zip(leaves, jax.tree.leaves(b), strict=True):
        x, y = x[0], y[0]
        if np.array_equal(x, y):
            continue
        label = jax.tree_util.keystr(path)
        field = path[-1].name if hasattr(path[-1], "name") else path[-1].key
        if x.dtype.kind == "f" and field != "anchors":
            differences[label] = float(np.max(np.abs(x - y)))
            atol = 1e-3 if field in force_fields else 1e-6
            if np.allclose(x, y, rtol=0., atol=atol):
                continue
        outside.append(label)
    return dict(exact=not differences and not outside, numeric_max_abs_deltas=differences, outside_tolerance=outside)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new output directory under outputs/")
    args = parser.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(ROOT / "outputs"):
        parser.error("--out must be under outputs/")
    cm = build_contact_model(make_unified_layout("compact_anchor"), Variant.DIRECTIONAL, shoe="toe-v1")
    m, dt = cm.native, cm.native.opt.timestep
    if (ARCHIVE / "model.xml").read_bytes() != cm.xml.encode():
        raise ValueError("Production toe-v1 XML differs from the archived replay model")
    tape_path = ARCHIVE / "unified-trace.npz"
    with np.load(tape_path, allow_pickle=False) as a:
        q, v, controls, intents = a["qpos"][0], a["qvel"][0], a["ctrl"], a["hand_intent"]
        np.testing.assert_allclose(a["time"], dt * np.arange(TICKS + 1), rtol=0., atol=1e-12)
        np.testing.assert_array_equal(a["anchors"][0], m.eq_data)
        if a["eq_active"][0].any() or controls[0].any() or not a["clean"][1:].all():
            raise ValueError("Archive must begin with an unactuated, unattached reset and complete cleanly")
    if (controls.shape != (TICKS + 1, m.nu) or not np.isfinite(controls).all()
            or np.any((controls < m.actuator_ctrlrange[:, 0]) | (controls > m.actuator_ctrlrange[:, 1]))
            or intents.shape != (TICKS + 1, 2) or not (intents[1] == 1).all() or intents[2:].any()):
        raise ValueError("Unexpected rest control tape")
    allowed = set(map(frozenset, zip(cm.collision_geoms, cm.hold_geoms[cm.source])))
    names = [tuple(m.geom(int(g)).name for g in pair) for pair in sorted(map(sorted, allowed))]
    pre = inspect_pose_geometry(m, q, names)
    rejected = [r.geoms for r in pre.violations if r.classification != "UNCERTIFIED"]
    if rejected or not pre.feasible and pre.reason != "Unsupported signed-distance geometry combination":
        raise ValueError(f"Native archive failed scratch preflight: {pre.reason}, {rejected}")

    out.mkdir()
    owner = WarpContactEnv(cm, 2)
    motors = MotorMap.from_model(m)
    target = np.broadcast_to(cm.source[:2], (2, 2)).astype(np.int32)
    print(f"{jax.devices()[0]}: resetting two worlds", flush=True)
    s = owner.reset(q, v)
    state = state_sample(s)
    zero_fields = ("ctrl", "time", "eq_active", "qfrc_applied", "xfrc_applied", "qfrc_actuator")
    if state["bad"].any() or any(state[k].any() for k in zero_fields) or (state["active_eq"] != -1).any():
        raise RuntimeError("Warp did not produce an unactuated, unattached reset")
    for key, val in (("qpos", q), ("qvel", v), ("anchors", m.eq_data)):
        np.testing.assert_array_equal(state[key], np.broadcast_to(val.astype(np.float32), state[key].shape))

    files = dict(model_sha256=cm.model_sha256, archive_model_identical=True,
                 archive_trace=str(tape_path.relative_to(ROOT)), tape_sha256=hashlib.sha256(tape_path.read_bytes()).hexdigest())
    report = dict(**files, contract=owner.contract, device=str(jax.devices()[0]), planned_ticks=TICKS,
                  thresholds=dict(rom_tol_rad=ROM_TOL, calm=CALM.tolist(), window_s=WINDOW,
                                  penetration_m=cm.rules.max_penetration_m, load_N=MIN_FOOT_LOAD,
                                  slip_mps=MAX_SLIP_SPEED, normal_dot=MIN_NORMAL_ALIGNMENT, toe_y_m=TOE_Y_M),
                  order=dict(limbs=LABELS, regions=REGIONS),
                  preflight=dict(classification=pre.classification, reason=pre.reason, counts=dict(pre.pair_counts)),
                  reset_qpos_fp32_max_abs_error=float(np.max(np.abs(state["qpos"][0] - q))),
                  chronology="Reset at archive index 0; control and intent at index k drive tick k.",
                  guard_note="Native guard reused. Applied/endpoint unexpected loads use Warp matched normal sums, "
                             "collision resultants and loaded_other, not per-row wrenches; current also checks exact "
                             "loaded pairs from present raw rows.")
    reset_epoch = jax.device_get(jax.jit(owner.measure)(s.data, s.active_eq, s.data.qvel))
    rows, _ = raw_current(cm, s.data)
    audit = foot_audit(cm, rows, reset_epoch)
    reset_rejected = []
    for w in range(owner.nworld):
        for r in rows if w == 0 else raw_current(cm, s.data, w)[0]:
            pair = frozenset(m.geom(g).id for g in r["pair"])
            gap = r["separation_m"]
            if gap <= -cm.rules.max_penetration_m or gap < -1e-6 and pair not in allowed:
                reset_rejected.append(dict(world=w, **r))
    report["reset"] = dict(epoch=epoch_report(cm, reset_epoch), feet=audit, rows=rows, rejected=reset_rejected)
    frames = []
    peak = np.zeros(2)

    def record(clean, intent, sample, current_audit):
        frames.append(dict(**{k: state[k][0] for k in ("time", "qpos", "qvel", "anchors", "eq_active", "ctrl")},
                           clean=clean, hand_intent=intent, peak_support_slip_mps=float(peak.max()),
                           rf_toe_load_fraction=current_audit["RF"]["raw_toe_57mm_share"],
                           foot_normal_N=np.asarray(sample["normal_N"])[2:],
                           foot_regions_N=np.asarray(sample["regions_N"])[2:]))

    record(False, intents[0], report["reset"]["epoch"], audit)
    required = dict(enumerate(cm.source))
    reasons = lambda a: [ReleaseReason(int(r)).name for r in a]
    status = "reset_penetration_stop" if reset_rejected else "complete"
    streak = best = ticks = 0
    issues = {}
    for k in range(1, TICKS + 1) if not reset_rejected else ():
        ctrl = np.broadcast_to(controls[k].astype(np.float32), (2, m.nu))
        intent = np.broadcast_to(intents[k].astype(np.int32), (2, 2))
        before = speed(SimpleNamespace(qvel=state["qvel"][0]), motors)
        new, step = owner.step(s, ctrl, intent, target)
        state, r = state_sample(new), jax.device_get(step)
        if k == 1:
            # The reference replay has identical inputs in both worlds. Change only one intent in a separate replay.
            committed = np.flatnonzero(state["active_eq"][1] >= 0)
            acquired = np.flatnonzero(r.acquired[1])
            hand = int((committed if committed.size else acquired)[-1]) if committed.size or acquired.size else 1
            mixed_intent = intent.copy()
            mixed_intent[1, hand] = 0
            mixed, result = owner.step(s, ctrl, mixed_intent, target)
            mixed_state, mixed_r = state_sample(mixed), jax.device_get(result)
            repeat, repeat_r = owner.step(s, ctrl, intent, target)
            against_mixed = compare_world((state, r), (mixed_state, mixed_r))
            against_repeat = compare_world((state, r), (state_sample(repeat), jax.device_get(repeat_r)))
            eq_id = cm.eq_lookup[hand, cm.source[hand]]
            declined_clean = bool(not mixed_r.eligible[1, hand] and not mixed_r.acquired[1, hand]
                                  and mixed_state["active_eq"][1, hand] == -1
                                  and not mixed_state["eq_active"][1, eq_id]
                                  and np.array_equal(mixed_state["anchors"][1, eq_id], m.eq_data[eq_id].astype(np.float32)))
            verified = bool(state["active_eq"][1, hand] == eq_id and declined_clean
                            and not against_mixed["outside_tolerance"] and not against_repeat["outside_tolerance"])
            report["independence"] = dict(verified=verified, declined=LABELS[hand], baseline_intent=intent.tolist(),
                mixed_intent=mixed_intent.tolist(), baseline_active_eq=state["active_eq"].tolist(),
                mixed_active_eq=mixed_state["active_eq"].tolist(), baseline_acquired=r.acquired.tolist(),
                mixed_acquired=mixed_r.acquired.tolist(), declined_no_anchor_or_link=declined_clean,
                comparison_atol=dict(force_N=1e-3, other_float=1e-6, discrete_and_anchors="exact"),
                unchanged_world_vs_mixed=against_mixed, unchanged_world_vs_repeat=against_repeat)
        s = new
        epochs = (r.applied, r.endpoint, r.current)
        rows, raw_pairs = raw_current(cm, s.data)
        audit = foot_audit(cm, rows, r.current)
        proxy = {}
        for label, e in zip(EPOCHS, epochs):
            outside = np.argwhere((np.linalg.norm(e.collision_world[0], axis=-1) > FORCE_TOLERANCE)
                                  | (e.contacts.normal_N[0] > FORCE_TOLERANCE))
            loaded = {frozenset((cm.collision_geoms[i], cm.hold_geoms[h])) for i, h in outside}
            if label == "current":
                loaded |= raw_pairs
            proxy[label] = SimpleNamespace(hand_hold=e.hand_hold[0], grip_valid=e.grip_valid[0],
                foot_support=e.foot_support[0], contacts=SimpleNamespace(slip_mps=e.contacts.slip_mps[0]), loaded_pairs=loaded)
        d = SimpleNamespace(**{k: v[0] for k, v in state.items()})
        issues = guard(SimpleNamespace(data=d, model=m),
                       SimpleNamespace(**proxy, release_reason=r.release_reason[0]), motors, required, allowed)
        for label, e in zip(EPOCHS, epochs):
            if e.bad[0]:
                issues.setdefault(label, []).append("bad_warp_solve")
            if e.loaded_other[0]:
                issues.setdefault(label, []).append("unexpected_load:unmatched_pair")
            np.maximum(peak, e.contacts.slip_mps[0, (2, 3), cm.source[2:]], out=peak)
        if state["bad"][0]:
            issues.setdefault("state", []).append("bad_warp_state")
        if k == 1 and not r.acquired[0].all():
            issues["capture"] = reasons(r.trial_reason[0])
        tick = dict(index=k, time_s=float(d.time), ctrl=d.ctrl.tolist(), acquired=r.acquired[0].tolist(),
                    eligible=r.eligible[0].tolist(), trial_reason=reasons(r.trial_reason[0]),
                    release_reason=reasons(r.release_reason[0]), violation_s=d.violation_s.tolist(),
                    current_feet=audit, current_rows=rows, **{name: epoch_report(cm, e) for name, e in zip(EPOCHS, epochs)})
        if k == 1:
            report["first_tick"] = tick
        ticks = k
        record(not issues, intents[k], tick["current"], audit)
        if issues:
            status = "guard_stop"
            break
        calm = (np.maximum(before, speed(d, motors)) <= CALM).all() and not d.violation_s.any()
        streak = streak + 1 if calm else 0
        best = max(streak, best)

    qualified = status == "complete" and best >= round(WINDOW / dt)
    report.update(status=status, issues=issues, steps=ticks, clean_ticks=sum(f["clean"] for f in frames),
                  longest_clean_calm_s=best * dt, rest_qualified=qualified, terminal_s=float(state["time"][0]),
                  last_tick=tick if ticks else None, peak_owner_slip_mps=peak.tolist())
    (out / "model.xml").write_text(cm.xml)
    np.savez_compressed(out / "unified-trace.npz", **{k: np.asarray([f[k] for f in frames],
                        dtype=float if k == "rf_toe_load_fraction" else None) for k in frames[0]})
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"{status}: {ticks}/{TICKS} ticks, rest_qualified={qualified}, issues={issues}")


if __name__ == "__main__":
    main()
