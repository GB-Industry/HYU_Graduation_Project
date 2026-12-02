#!/usr/bin/env python3
"""Bounded C-only Native CPU witnesses for four-contact edging and loaded posture."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import monotonic

import mujoco
import numpy as np

if __package__:
    # The historical edging probe imports its siblings as scripts.
    sys.path.append(str(Path(__file__).resolve().parent))
from probe_whole_body_edging import (BANDS, HOLD, MIN_BAND, MIN_BW, MIN_CENTROID, MIN_TILT, POSE_SPEED,
                                     RAMP, SETTLE, WINDOW, PatchAuditEnv, longest)
from probe_large_body_motion import (CASES as MOTIONS, EPOCHS, FEET, LABELS, Probe, guard,
                                     reference_tick, smooth, span, speed, trace_digest)
from boulder_v1.support import MAX_SLIP_SPEED
from boulder_v1.unified_body import Variant
from boulder_v1.unified_native import ReleaseReason


LAYOUTS = ("compact_anchor", "slab", "wide")
CASES = ("neutral", "inside", "outside", "roll", "rise")
PHASES = ("settle", "ramp", "hold")
ROTATIONS = ("pelvis_world", "chest_world", "chest_about_pelvis", "right_thigh_about_pelvis")
POINT_COLUMNS = ("world_x_m", "world_y_m", "world_z_m", "shoe_x", "shoe_y", "shoe_z",
                 "normal_x", "normal_y", "normal_z", "normal_N", "slip_mps", "separation_m", "admissible")
ROLL_DEG, RISE_M = 15., .040


def rotation_deg(rot, reference):
    cos = .5 * ((rot * reference).sum(axis=(-2, -1)) - 1.)
    return np.rad2deg(np.arccos(np.clip(cos, -1., 1.)))


def trial(probe, layout, case, baseline, deadline):
    cm, motors, prep = probe.cm, probe.motors, probe.prep
    band = BANDS.index(case) if case in BANDS else None
    if case == "neutral":
        offsets, ramp, end = {}, RAMP, SETTLE + MOTIONS["roll-coordinated"].duration_s
    elif band is not None:
        offsets = {"right_ankle_roll": -24. if case == "inside" else 24.}
        if case == "outside" and layout == "compact_anchor":
            offsets["right_hip_roll"] = -5.
        ramp, end = RAMP, SETTLE + RAMP + HOLD
    else:
        motion = MOTIONS["roll-coordinated" if case == "roll" else "rise"]
        offsets = {n: float(np.rad2deg(span(n) * v)) for n, v in motion.offsets.items()}
        ramp, end = motion.ramp_s, SETTLE + motion.duration_s

    env = PatchAuditEnv(cm, prep.qpos, "right", case if band is not None else None)
    m, d, dt = env.model, env.data, env.dt
    ff = np.asarray(prep.torque_ff)
    base = np.asarray(prep.qpos)[motors.qadr]
    goal = np.clip(base + np.deg2rad([offsets.get(n, 0.) for n in motors.names]), *motors.limits.T)
    ref, rate = base.copy(), np.zeros(m.nu)
    n0, hold, total = (round(t / dt) for t in (SETTLE, SETTLE + ramp, end))
    pelvis, chest, thigh = (m.body(n).id for n in ("pelvis", "chest", "right_thigh"))
    waist_roll = motors.names.index("waist_roll")
    foot = (FEET, cm.source[2:])
    bw = float(m.body_subtreemass[probe.root] * np.linalg.norm(m.opt.gravity))
    rows, points, point_offsets = [], [], [0]
    failure, capture = None, None
    for tick in range(total):
        phase = 0 if tick < n0 else 1 if tick < hold else 2
        if monotonic() >= deadline:
            failure = dict(kind="wall_time_budget", next_tick=tick + 1)
            break
        pre_speed = speed(d, motors)
        pre_vel = d.qvel[motors.vadr].copy()
        intent = np.full(2, int(tick == 0))
        try:
            wanted = base + smooth((tick - n0) * dt / ramp) * (goal - base)
            # Edging reproduces the historical cubic schedule; motion uses the stance limiter.
            if case in ("roll", "rise"):
                ref, rate = reference_tick(ref, rate, wanted, motors.limits, dt)
            else:
                ref = wanted
            ctrl = np.clip((ff + motors.kp * (ref - d.qpos[motors.qadr]) - motors.kd * pre_vel)
                           / motors.gear, *m.actuator_ctrlrange.T)
            env.patches.clear()
            step = env.step(ctrl, intent, cm.source[:2])
        except (RuntimeError, ValueError) as exc:
            failure = dict(kind="operational_abort", tick=tick + 1, reason=str(exc))
            break
        epochs = (step.applied, step.endpoint, step.current)
        patches = [env.patches[id(e)] for e in epochs]
        issues = guard(env, step, motors, probe.required, probe.allowed)
        if tick == 0:
            capture = dict(acquired=step.acquired.tolist(), trial_reason=[ReleaseReason(int(r)).name for r in step.trial_reason])
            if not step.acquired.all():
                issues["capture"] = capture
        bad_patch = [name for name, p in zip(EPOCHS, patches)
                     if not p["valid"] or p["peak_slip_mps"] > MAX_SLIP_SPEED]
        if bad_patch:
            issues["right_shoe_patch"] = bad_patch
        if issues:
            failure = dict(kind="operational_abort" if "state" in issues else "guard_failure", tick=tick + 1,
                           time_s=float(d.time), phase=PHASES[phase], reasons=issues)
            if "state" in issues:
                break
        for p in patches:
            points.extend([*r["world_m"], *r["shoe_normalized"], *r["normal_world"], r["normal_N"],
                           r["slip_mps"], r["separation_m"], r["admissible"]] for r in p["points"])
            point_offsets.append(len(points))
        current = step.current
        rp, rc, rt = d.xmat[[pelvis, chest, thigh]].reshape(3, 3, 3)
        speeds = np.maximum(pre_speed, speed(d, motors))
        rows.append(dict(qpos=d.qpos.copy(), qvel=d.qvel.copy(), time=float(d.time), anchors=m.eq_data.copy(),
                         eq_active=d.eq_active.copy(), ctrl=ctrl, ref_rad=ref.copy(), phase=phase, intent=intent,
                         clean=not issues, calm=np.all(speeds <= POSE_SPEED), speeds=speeds,
                         motor_work_J=np.sum(np.abs(ctrl * motors.gear * pre_vel)) * dt,
                         epoch_time_s=[e.time_s for e in epochs], hand_hold=[e.hand_hold for e in epochs],
                         grip_valid=[e.grip_valid for e in epochs], foot_support=[e.foot_support[FEET-2, cm.source[2:]] for e in epochs],
                         stamina=step.stamina.copy(), violation_s=step.violation_s.copy(), release_reason=step.release_reason,
                         force_world_N=np.vstack((-current.load_world, current.collision_world[foot])),
                         foot_N=[e.contacts.normal_N[foot] for e in epochs],
                         foot_slip_mps=[e.contacts.slip_mps[foot] for e in epochs],
                         patch_slip_mps=[p["peak_slip_mps"] for p in patches], foot_bands_N=current.contacts.regions_N[foot],
                         patch_bottom_N=[p["bottom_N"] for p in patches], patch_band_N=[p["band_N"] for p in patches],
                         patch_fraction=[p["band_fraction"] for p in patches], patch_centroid=[p["signed_centroid"] for p in patches],
                         patch_tilt_deg=[p["signed_tilt_deg"] for p in patches], patch_distinct=[p["distinct"] for p in patches],
                         com_xyz_m=d.subtree_com[probe.root].copy(), pelvis_xyz_m=d.xpos[pelvis].copy(),
                         limb_xyz_m=d.site_xpos[cm.limb_sites].copy(), body_rotation=np.stack((rp, rc, rp.T @ rc, rp.T @ rt))))
        if failure:
            break

    reached_end = len(rows) == total and failure is None
    summary = dict(status=failure["kind"] if failure else "complete", steps=len(rows), capture=capture, failure=failure,
                   ramp_s=ramp, simulated_horizon_s=total * dt, bodyweight_N=bw,
                   requested_offsets_deg=offsets, bounded_offsets_deg={n: float(np.rad2deg(goal[k] - base[k]))
                   for k, n in enumerate(motors.names) if n in offsets}, sustained={})
    if not rows:
        return summary, {}
    a = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    a.update(point_offsets=np.asarray(point_offsets), point_rows=np.asarray(points).reshape(-1, len(POINT_COLUMNS)))
    a["peak_support_slip_mps"] = np.maximum.accumulate(np.maximum(a["foot_slip_mps"].max(axis=(1, 2)),
                                                                 a["patch_slip_mps"].max(axis=1)))
    summary.update(peak_foot_slip_mps=float(a["peak_support_slip_mps"][-1]), abs_motor_work_J=float(a["motor_work_J"].sum()))
    i0 = n0 - 1 if len(rows) >= n0 else 0
    for key, xyz in (("root", "pelvis_xyz_m"), ("com", "com_xyz_m")):
        a[key + "_displacement_m"] = a[xyz] - a[xyz][i0]
    a["hinge_delta_deg"] = np.rad2deg(a["qpos"][:, motors.qadr] - a["qpos"][i0, motors.qadr])
    a["rotation_deg"] = rotation_deg(a["body_rotation"], a["body_rotation"][i0])
    if baseline and len(baseline["time"]) >= len(rows) and np.all(baseline["clean"][:len(rows)]):
        a["neutral_pelvis_delta_m"] = a["pelvis_xyz_m"] - baseline["pelvis_xyz_m"][:len(rows)]
        a["neutral_rotation_deg"] = rotation_deg(a["body_rotation"], baseline["body_rotation"][:len(rows)])
    calm_hold = a["clean"] & a["calm"] & (a["phase"] == 2)

    def window(mask):
        start, stop = longest(mask)
        result = dict(seconds=(stop - start) * dt, passed=bool(reached_end and stop - start >= round(WINDOW / dt)))
        if stop > start:
            part = slice(start, stop)
            result.update(interval_s=[float(a["epoch_time_s"][start, 0]), float(a["time"][stop-1])],
                          endpoint_indices=[int(start), int(stop-1)],
                          pelvis_z_mm=extrema(1000 * a["root_displacement_m"][part, 2]),
                          torso_about_pelvis_deg=extrema(a["rotation_deg"][part, 2]),
                          right_hip_rotation_deg=extrema(a["rotation_deg"][part, 3]),
                          waist_roll_deg=extrema(a["hinge_delta_deg"][part, waist_roll]),
                          right_foot_peak_slip_mmps=1000 * float(a["patch_slip_mps"][part].max()))
            if "neutral_pelvis_delta_m" in a:
                result.update(pelvis_vs_neutral_mm=extrema(1000 * a["neutral_pelvis_delta_m"][part], axis=0),
                              torso_vs_neutral_deg=extrema(a["neutral_rotation_deg"][part, 2]))
        return result

    summary["sustained"]["calm"] = window(calm_hold)
    if band is not None:
        criteria = dict(bottom=a["patch_bottom_N"] >= MIN_BW * bw, fraction=a["patch_fraction"][:, :, band] >= MIN_BAND,
                        centroid=a["patch_centroid"][:, :, band] >= MIN_CENTROID, points=a["patch_distinct"] >= 2,
                        tilt=a["patch_tilt_deg"][:, :, band] >= MIN_TILT)
        a["edge_checks"] = np.stack(list(criteria.values()), axis=-1)
        a["loaded_edge"] = calm_hold & a["edge_checks"][..., :-1].all(axis=(1, 2))
        a["tilted_edge"] = a["loaded_edge"] & criteria["tilt"].all(axis=1)
        # Attribute the tilt miss only on intervals already meeting all load and point criteria.
        summary["loaded_edge_below_tilt_s"] = float((a["loaded_edge"] & ~a["tilted_edge"]).sum() * dt)
        for metric in ("loaded_edge", "tilted_edge"):
            result = summary["sustained"][metric] = window(a[metric])
            if result["seconds"]:
                start, end = result["endpoint_indices"]
                part = slice(start, end+1)
                for key in ("patch_band_N", "patch_fraction", "patch_centroid", "patch_tilt_deg"):
                    result[key] = extrema(a[key][part, :, band])
                for key in ("patch_bottom_N", "patch_distinct"):
                    result[key] = extrema(a[key][part])
                if baseline and len(baseline["time"]) > end:
                    result["neutral_same_interval_band_N"] = extrema(baseline["patch_band_N"][part, :, band])
    elif case in ("roll", "rise"):
        if "neutral_pelvis_delta_m" in a:
            if case == "roll":
                moved = ((a["rotation_deg"][:, 2] >= ROLL_DEG) & (a["neutral_rotation_deg"][:, 2] >= ROLL_DEG)
                         & (a["hinge_delta_deg"][:, waist_roll] <= -ROLL_DEG))
            else:
                moved = (a["root_displacement_m"][:, 2] >= RISE_M) & (a["neutral_pelvis_delta_m"][:, 2] >= RISE_M)
            a["loaded_motion"] = calm_hold & moved
            summary["sustained"]["loaded_motion"] = window(a["loaded_motion"])
        else:
            summary["sustained"]["loaded_motion"] = dict(passed=False, reason="no time-matched clean neutral")
    return summary, a


def extrema(values, axis=None):
    return [values.min(axis=axis).tolist(), values.max(axis=axis).tolist()]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--layout", action="append", choices=LAYOUTS)
    p.add_argument("--case", action="append", choices=CASES, help="repeatable; always runs neutral first")
    p.add_argument("--budget-s", type=float, default=150., help="global probe wall budget (1-180 s)")
    p.add_argument("--out", type=Path, required=True, help="new directory under ignored outputs/")
    args = p.parse_args(argv)
    outputs = Path(__file__).resolve().parents[1] / "outputs"
    out = args.out.resolve()
    if out == outputs or not out.is_relative_to(outputs) or not out.parent.is_dir() or out.exists():
        p.error("--out must be a new directory under outputs with an existing parent")
    if not 1. <= args.budget_s <= 180.:
        p.error("--budget-s must be in [1, 180]")
    out.mkdir()
    start = monotonic()
    deadline = start + args.budget_s
    layouts = tuple(dict.fromkeys(args.layout or LAYOUTS))
    cases = tuple(dict.fromkeys(("neutral", *(args.case or CASES))))
    report = dict(schema="c_loaded_pose_motion_v1", backend="MuJoCo Native CPU", mujoco=mujoco.__version__,
                  variant=Variant.DIRECTIONAL.value, budget_s=args.budget_s, planned_cases=cases,
                  phase_order=PHASES, epoch_order=EPOCHS, limb_order=LABELS, band_order=BANDS, fk_rotation_order=ROTATIONS,
                  audited_shoe="RF", point_columns=POINT_COLUMNS, edge_check_order=("bottom", "fraction", "centroid", "points", "tilt"),
                  dwell_s=WINDOW, settle_s=SETTLE, thresholds=dict(bodyweight_fraction=MIN_BW, band_fraction=MIN_BAND,
                  centroid=MIN_CENTROID, distinct_points=2, tilt_deg=MIN_TILT, slip_mps=MAX_SLIP_SPEED,
                  calm_speed=POSE_SPEED.tolist(), roll_deg=ROLL_DEG, rise_m=RISE_M), layouts={})
    for layout in layouts:
        entry = report["layouts"][layout] = dict(trials={})
        probe = Probe(Variant.DIRECTIONAL, layout) if monotonic() < deadline else None
        if probe is not None:
            cm, prep = probe.cm, probe.prep
            entry.update(model_sha256=cm.model_sha256, preparation_failure=prep.failure_reason, dt_s=probe.dt,
                         source=[cm.hold_ids[h] if h >= 0 else None for h in cm.source], motor_order=probe.motors.names,
                         source_qpos=prep.qpos, source_ff_Nm=prep.torque_ff)
        neutral = None
        for case in cases:
            if probe is None or monotonic() >= deadline:
                result, arrays = dict(status="not_run_wall_time_budget"), {}
            elif prep.failure_reason or prep.qpos is None or prep.torque_ff is None or not probe.required:
                result, arrays = dict(status="source_preparation_blocked"), {}
            else:
                result, arrays = trial(probe, layout, case, neutral, deadline)
            if case == "neutral" and result["status"] == "complete":
                neutral = arrays
            if arrays:
                folder = out / layout / case
                folder.mkdir(parents=True)
                (folder / "model.xml").write_text(cm.xml)
                np.savez_compressed(folder / "unified-trace.npz", **arrays)
                result.update(trace=str((folder / "unified-trace.npz").relative_to(out)), trace_sha256=trace_digest(arrays))
            entry["trials"][case] = result
            print(f"{layout}/{case}: {result['status']} " + ", ".join(
                f"{k}={v['seconds']:.3f}s" for k, v in result.get("sustained", {}).items() if "seconds" in v), flush=True)
        report["wall_s"] = monotonic() - start
        (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(out / "report.json")


if __name__ == "__main__":
    main()
