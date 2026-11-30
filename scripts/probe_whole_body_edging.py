#!/usr/bin/env python3
"""Time-boxed CPU Native whole-body shoe-load probe; outputs JSON, not a route qualification."""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path
import sys
from time import monotonic

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from boulder_v1.support import FORCE_TOLERANCE, MAX_SLIP_SPEED, MIN_NORMAL_ALIGNMENT
from boulder_v1.unified_body import Variant
from boulder_v1.unified_contact import build_contact_model
from boulder_v1.unified_layouts import UNIFIED_LAYOUT_NAMES, make_unified_layout
from boulder_v1.unified_native import NativeContactEnv
from boulder_v1.unified_preparation import prepare_unified_source
from qualify_unified_contact import MotorMap


SIDES = {"left": 2, "right": 3}
BANDS = ("toe", "heel", "inside", "outside")
LAYOUTS = ("compact_anchor", "asymmetric_high_step")
SETTLE, RAMP, HOLD = .65, .90, 1.45
WINDOW = .50
MIN_BW, MIN_BAND, MIN_CENTROID, MIN_TILT = .15, .70, .50, 3.
POSE_SPEED = np.array([.02, .05, .10])


class PatchAuditEnv(NativeContactEnv):
    """Read the actual assembled points at Native's own solve/velocity epochs."""

    def __init__(self, cm, pose, side, case):
        self.patches = {}
        self.foot = SIDES[side]
        self.band = BANDS.index(case) if case else 0
        medial = 1 if side == "left" else -1
        self.axes = np.array([[0., 1., 0.], [0., -1., 0.], [medial, 0., 0.], [-medial, 0., 0.]])
        super().__init__(cm, pose)

    def _measure(self, d, time_s, active_eq, qvel):
        epoch = super()._measure(d, time_s, active_eq, qvel)
        cm, m, i = self.contact_model, self.model, self.foot
        h = cm.source[i]
        shoe, ledge = cm.limb_geoms[i], cm.hold_geoms[h]
        center = d.geom_xpos[shoe]
        rot = d.geom_xmat[shoe].reshape(3, 3)
        tread = cm.foot_normals[h]
        wrench = np.empty(6)
        bottom = 0.
        band_load = np.zeros(4)
        moment = np.zeros(4)
        points, distinct = [], []
        peak_slip = 0.
        valid = True
        for j, c in enumerate(d.contact):
            if {c.geom1, c.geom2} != {shoe, ledge} or not self._assembled(d, j, c):
                continue
            mujoco.mj_contactForce(m, d, j, wrench)
            fn = float(wrench[0])
            if fn <= FORCE_TOLERANCE:
                continue
            n = c.frame[:3] * (1. if c.geom2 == shoe else -1.)
            v = self._pair_velocity(d, i, h, c.pos, qvel)
            slip = float(np.linalg.norm(v - n * (v @ n)))
            peak_slip = max(peak_slip, slip)
            local = ((c.pos - center) @ rot) / m.geom_size[shoe]
            scores = self.axes @ local
            admissible = bool(-self.rules.max_penetration_m < c.dist <= 0.
                              and min(rot[:, 2] @ n, tread @ n) >= MIN_NORMAL_ALIGNMENT
                              and c.dim == 3 and np.sum(np.abs(wrench[1:3]) / c.friction[:2])
                              <= fn + FORCE_TOLERANCE)
            valid &= admissible
            if admissible and local[2] <= -.8:
                bottom += fn
                band_load += fn * (scores >= .6)
                moment += fn * scores
                if scores[self.band] >= .6 and all(np.linalg.norm(c.pos - p) >= .001 for p in distinct):
                    distinct.append(c.pos.copy())
            points.append(dict(world_m=c.pos.tolist(), shoe_normalized=local.tolist(), normal_world=n.tolist(),
                               normal_N=fn, slip_mps=slip, separation_m=float(c.dist), admissible=admissible))
        fraction = band_load / bottom if bottom else np.zeros(4)
        centroid = moment / bottom if bottom else np.zeros(4)
        tilt = np.rad2deg(np.arcsin(np.clip(-(self.axes @ rot.T) @ tread, -1., 1.)))
        self.patches[id(epoch)] = dict(bottom_N=bottom, band_N=band_load, band_fraction=fraction,
                                      signed_centroid=centroid, signed_tilt_deg=tilt, distinct=len(distinct),
                                      points=points, valid=valid, peak_slip_mps=peak_slip)
        return epoch


def longest(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return max(zip(edges[::2], edges[1::2]), key=lambda p: p[1] - p[0], default=(0, 0))


def trial(cm, prep, side, case, ankle_deg, hip_deg, deadline):
    pose, ff = np.asarray(prep.qpos), np.asarray(prep.torque_ff)
    motors = MotorMap.from_model(cm.native)
    env = PatchAuditEnv(cm, pose, side, case)
    m, d, dt = env.model, env.data, env.dt
    src, i, band = cm.source, env.foot, env.band
    ls = np.arange(4)
    allowed = {frozenset((cm.limb_geoms[j], cm.hold_geoms[h])) for j, h in enumerate(src)}
    base = pose[motors.qadr]
    goal = base.copy()
    if case:
        axis = "pitch" if case == "toe" else "roll"
        medial = 1 if side == "left" else -1
        sign = {"toe": -1, "inside": medial, "outside": -medial}[case]
        for name, deg in ((f"{side}_ankle_{axis}", sign * ankle_deg), (f"{side}_hip_{axis}", hip_deg)):
            k = motors.names.index(name)
            goal[k] = np.clip(base[k] + np.deg2rad(deg), *motors.limits[k])
    deltas = {n: float(np.rad2deg(b - a)) for n, a, b in zip(motors.names, base, goal) if a != b}
    load_min = MIN_BW * m.body_subtreemass[m.body("climber_root").id] * np.linalg.norm(m.opt.gravity)
    rows, frames, failure_first = [], [], {}
    capture = None
    release = set()
    error = None
    total = round((SETTLE + RAMP + HOLD) / dt)
    hold_start = round((SETTLE + RAMP) / dt)
    shoe_initial = d.geom_xpos[cm.limb_geoms[2:]].copy()
    for tick in range(total):
        if tick % 25 == 0 and monotonic() >= deadline:
            error = "wall_time_budget"
            break
        u = np.clip((tick * dt - SETTLE) / RAMP, 0., 1.)
        ref = base + (goal - base) * (u * u * (3. - 2. * u))
        ctrl = (motors.kp * (ref - d.qpos[motors.qadr]) - motors.kd * d.qvel[motors.vadr] + ff) / motors.gear
        ctrl = np.clip(ctrl, *m.actuator_ctrlrange.T)
        env.patches.clear()
        try:
            step = env.step(ctrl, np.full(2, int(tick == 0)), src[:2])
        except (RuntimeError, ValueError) as exc:
            error = f"{type(exc).__name__}: {exc}"
            break
        if tick == 0:
            capture = step.acquired.tolist()
        release.update(int(r) for r in step.release_reason if r)
        epochs = (step.applied, step.endpoint, step.current) if step.current is not step.endpoint else (step.applied, step.endpoint)
        patches = [env.patches[id(e)] for e in epochs]
        speeds = np.array([np.linalg.norm(d.qvel[:3]), np.linalg.norm(d.qvel[3:6]),
                           np.max(np.abs(d.qvel[motors.vadr]))])
        native_slip = np.maximum.reduce([e.contacts.slip_mps[ls[2:], src[2:]] for e in epochs])
        feet_slip = native_slip.copy()
        feet_slip[i - 2] = max(feet_slip[i - 2], *(p["peak_slip_mps"] for p in patches))
        rom = np.maximum(motors.limits[:, 0] - d.qpos[motors.qadr], d.qpos[motors.qadr] - motors.limits[:, 1]).max()
        guards = dict(hands=all(np.all((e.hand_hold == src[:2]) & e.grip_valid) for e in epochs) and not release,
                      feet=all(np.all(e.foot_support[ls[:2], src[2:]]) for e in epochs),
                      no_unintended_load=not any(e.loaded_pairs - allowed for e in epochs),
                      slip=bool(np.all(feet_slip <= MAX_SLIP_SPEED)), rom=bool(rom <= 1e-6),
                      patch_contacts=all(p["valid"] for p in patches))
        inputs_clean = not (d.qfrc_applied.any() or d.xfrc_applied.any())
        physical = all(guards.values()) and inputs_clean
        patch = dict(bottom_load=all(p["bottom_N"] >= load_min for p in patches),
                     band_fraction=all(p["band_fraction"][band] >= MIN_BAND for p in patches),
                     centroid=all(p["signed_centroid"][band] >= MIN_CENTROID for p in patches),
                     distinct=all(p["distinct"] >= 2 for p in patches),
                     stable=bool(np.all(speeds <= POSE_SPEED)))
        tilted = all(p["signed_tilt_deg"][band] >= MIN_TILT for p in patches)
        for name, ok in {**guards, "no_external_load": inputs_clean}.items():
            if not ok:
                failure_first.setdefault(name, float(d.time))
        if tick >= hold_start:
            for name, ok in {**patch, "tilt": tilted}.items():
                if not ok:
                    failure_first.setdefault(name, float(d.time))
        rows.append(dict(physical=physical, stable=physical and patch["stable"],
                         edge=physical and all(patch.values()), tilted=physical and all(patch.values()) and tilted,
                         normal_N=np.stack([e.contacts.normal_N[ls[2:], src[2:]] for e in epochs]),
                         native_band_N=np.stack([e.contacts.regions_N[ls[2:], src[2:]] for e in epochs]),
                         bottom_N=[p["bottom_N"] for p in patches], band_N=[p["band_N"] for p in patches],
                         fraction=[p["band_fraction"] for p in patches], centroid=[p["signed_centroid"] for p in patches],
                         tilt_deg=[p["signed_tilt_deg"] for p in patches], point_count=[p["distinct"] for p in patches],
                         slip_mps=feet_slip, speed=speeds, root_drift_m=np.linalg.norm(d.qpos[:3] - pose[:3]),
                         shoe_drift_m=np.linalg.norm(d.geom_xpos[cm.limb_geoms[2:]] - shoe_initial, axis=1),
                         motor_utilization=np.max(np.abs(ctrl))))
        frames.append((d.qpos.copy(), ctrl, patches[0]["points"], patches[-1]["points"]))

    complete = len(rows) == total
    clean = complete and all(r["physical"] for r in rows)
    result = dict(side=side, case=case or "unperturbed", requested_ankle_magnitude_deg=ankle_deg,
                  requested_hip_deg=hip_deg, actual_setpoint_offsets_deg=deltas, duration_s=len(rows) * dt,
                  complete=complete, error=error, first_failing_endpoint_s=failure_first, source_capture=capture,
                  release_codes=sorted(release), physical_entire_rollout=clean, minimum_bottom_load_N=load_min)

    def summary(a, b):
        if b <= a:
            return dict(duration_s=0.)
        subset = rows[a:b]
        keys = ("normal_N", "native_band_N", "bottom_N", "band_N", "fraction", "centroid", "tilt_deg",
                "point_count", "slip_mps", "speed", "root_drift_m", "shoe_drift_m", "motor_utilization")
        spans = {}
        for k in keys:
            vals = np.concatenate([r[k] for r in subset], axis=0) if k in keys[:8] else np.asarray([r[k] for r in subset])
            spans[k] = [vals.min(axis=0).tolist(), vals.max(axis=0).tolist()]
        q, ctrl, p0, p1 = frames[b - 1]
        joint_motion = {name: float(np.rad2deg(q[motors.qadr[k]] - base[k]))
                        for k, name in enumerate(motors.names) if name in deltas}
        return dict(interval_s=[a * dt, b * dt], duration_s=(b - a) * dt, ranges=spans,
                    representative_endpoint=dict(time_s=b * dt, qpos=q.tolist(), ctrl=ctrl.tolist(),
                                                 perturbed_joint_motion_deg=joint_motion,
                                                 applied_points=p0, endpoint_points=p1))

    for key in ("stable", "edge", "tilted"):
        a, b = longest([r[key] for r in rows[hold_start:]])
        result[key + "_window"] = summary(hold_start + a, hold_start + b)
        result[key + "_pass"] = bool(clean and (b - a) >= round(WINDOW / dt))
    result["terminal_comparison"] = summary(max(hold_start, len(rows) - round(WINDOW / dt)), len(rows))
    result["full_motion"] = {k: np.max([r[k] for r in rows], axis=0).tolist()
                             for k in ("root_drift_m", "shoe_drift_m", "speed", "slip_mps", "motor_utilization")} if rows else {}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", action="append", choices=UNIFIED_LAYOUT_NAMES)
    parser.add_argument("--side", choices=SIDES, default="right")
    parser.add_argument("--variant", choices=("body-v1", "directional-v1"), default="body-v1")
    parser.add_argument("--ankle-deg", action="append", type=int, choices=(8, 16, 24))
    parser.add_argument("--hip-deg", action="append", type=int, choices=(0, -3, 3))
    parser.add_argument("--budget-s", type=float, default=90.)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not 1. <= args.budget_s <= 180.:
        parser.error("wall-time budget must be in [1, 180] seconds")
    if args.out:
        outputs = Path(__file__).resolve().parents[1] / "outputs"
        if not args.out.resolve().is_relative_to(outputs) or not args.out.parent.is_dir():
            parser.error("output must be under the existing ignored outputs directory")
    start = monotonic()
    deadline = start + args.budget_s
    layouts = {}
    requested = tuple(dict.fromkeys(args.layout or LAYOUTS))
    for name in requested:
        if monotonic() >= deadline:
            break
        cm = build_contact_model(make_unified_layout(name), Variant(args.variant))
        prep = prepare_unified_source(cm)
        layouts[name] = (cm, prep, dict(model_sha256=cm.model_sha256, preparation_failure=prep.failure_reason,
                                       holds=[cm.hold_ids[h] if h >= 0 else None for h in cm.source],
                                       source_qpos=prep.qpos if not prep.failure_reason else None,
                                       source_ff_Nm=prep.torque_ff, trials=[]))
    # Interleave layouts and cases so a wall budget does not favor one geometry or band.
    ankles = tuple(dict.fromkeys(args.ankle_deg or (16, 24, 8)))
    hips = tuple(dict.fromkeys(args.hip_deg or (0, -3, 3)))
    pairs = [(0, 0)] + [(ankle, hip) for hip, ankle in product(hips, ankles)]
    planned = 0
    for ankle, hip in pairs:
        for case in (BANDS[0], *BANDS[2:]) if ankle else (None,):
            for cm, prep, log in layouts.values():
                if prep.failure_reason:
                    continue
                planned += 1
                if monotonic() < deadline:
                    log["trials"].append(trial(cm, prep, args.side, case, ankle, hip, deadline))
    reports = {name: log for name, (_, _, log) in layouts.items()}
    report = dict(schema="whole_body_edging_probe_v1", backend="MuJoCo Native CPU", mujoco=mujoco.__version__,
                  variant=args.variant, layouts=reports, requested_layouts=requested, side=args.side,
                  requested_ankle_magnitudes_deg=ankles, requested_hip_offsets_deg=hips,
                  planned_trials=planned, completed_trials=sum(t["complete"] for log in reports.values() for t in log["trials"]),
                  wall_s=monotonic() - start, budget_s=args.budget_s, dt_s=.002, phases_s=[SETTLE, RAMP, HOLD],
                  band_order=BANDS, feet_order=list(SIDES), speed_order=["root_linear_mps", "root_angular_rad_s", "max_joint_rad_s"],
                  guards=dict(slip_mps=MAX_SLIP_SPEED, normal_alignment=MIN_NORMAL_ALIGNMENT, stable_speed=POSE_SPEED.tolist(),
                              window_s=WINDOW, bottom_bodyweight_fraction=MIN_BW, band_fraction=MIN_BAND,
                              signed_centroid=MIN_CENTROID, signed_tilt_deg=MIN_TILT, band_normalized_cutoff=.6,
                              sole_bottom_normalized_z_max=-.8, distinct_band_points=2, point_spacing_m=.001),
                  scope="Static setpoint perturbations; no pose or velocity writes after reset. Pass requires all rollout "
                        "physical guards plus a continuous post-ramp window. Band loads overlap. Edge passes are load-"
                        "concentration passes, not exclusive edge contact; "
                        "tilted passes additionally require measured shoe tilt. Baseline is an unperturbed comparator.")
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
