#!/usr/bin/env python3
"""Read-only CPU audit of local C archives; emit JSON to stdout."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from boulder_v1.unified_body import Variant
from boulder_v1.unified_contact import build_contact_model
from boulder_v1.unified_layouts import make_unified_layout
from boulder_v1.unified_native import NativeContactEnv


def read_json(path):
    return json.loads(path.read_text())


def trace(folder):
    return np.load(folder / "unified-trace.npz", allow_pickle=False)


def check_digest(arrays, expected):
    digest = hashlib.sha256()
    for key in sorted(arrays):
        digest.update(key.encode() + b"\0")
        digest.update(np.ascontiguousarray(arrays[key]).tobytes())
    assert digest.hexdigest() == expected


def bounds(x):
    return np.stack((np.min(x, axis=0), np.max(x, axis=0))).tolist()


def edges(root):
    report = read_json(root / "report.json")
    results = {}
    for layout, entry in report["layouts"].items():
        cm = build_contact_model(make_unified_layout(layout), Variant.DIRECTIONAL)
        shoe, h = cm.limb_geoms[3], cm.source[3]
        n = cm.foot_normals[h]
        for case in ("neutral", "inside", "outside"):
            trial = entry["trials"][case]
            folder = (root / trial["trace"]).parent
            assert hashlib.sha256((folder / "model.xml").read_bytes()).hexdigest() == cm.model_sha256
            with trace(folder) as f:
                a = dict(f)
                check_digest(a, trial["trace_sha256"])
                first, last = trial["sustained"]["calm" if case == "neutral" else "loaded_edge"]["endpoint_indices"]
                assert first > 0
                s = slice(first, last + 1)
                offsets = a["point_offsets"][3 * first:3 * (last + 1) + 1]
                pts = a["point_rows"][offsets[0]:offsets[-1]]
                epoch = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
                x, y, z = pts[:, 3:6].T
                valid = pts[:, 12].astype(bool) & (z <= -.8)
                toe, heel, medial, lateral = y >= .6, y <= -.6, x <= -.6, x >= .6

                def load(mask):
                    return np.bincount(epoch, weights=np.where(valid & mask, pts[:, 9], 0.), minlength=len(offsets) - 1)

                bottom = load(True)
                bands = np.stack([load(mask) for mask in (toe, heel, medial, lateral)], axis=1)
                np.testing.assert_allclose(bottom, a["patch_bottom_N"][s].ravel(), rtol=0, atol=1e-10)
                np.testing.assert_allclose(bands, a["patch_band_N"][s].reshape(-1, 4), rtol=0, atol=1e-10)
                overlaps = np.stack([load(mask) for mask in (toe & medial, toe & lateral)], axis=1)
                target = medial if case == "inside" else lateral
                selected = pts[valid & target, 3:6]

                # Applied uses the previous endpoint pose; endpoint/current share qpos even if grip flags differ.
                d = mujoco.MjData(cm.native)
                rotations = []
                for q in a["qpos"][first - 1:last + 1]:
                    d.qpos[:] = q
                    mujoco.mj_kinematics(cm.native, d)
                    rotations.append(d.geom_xmat[shoe].reshape(3, 3).copy())
                r = np.asarray(rotations)
                r = np.stack((r[:-1], r[1:], r[1:]), axis=1)
                tilt = np.rad2deg(np.arcsin(np.clip(n @ r, -1., 1.)))
                tilt = tilt[..., [1, 1, 0, 0]] * [-1, 1, 1, -1]
                np.testing.assert_allclose(tilt, a["patch_tilt_deg"][s], rtol=0, atol=1e-9)
                angles = np.rad2deg(np.arctan2(-r[..., 0, 1], r[..., 1, 1]))
                results[f"{layout}/{case}"] = dict(
                    window_s=(last - first + 1) * entry["dt_s"],
                    bands_pct=bounds(100 * bands / bottom[:, None]),
                    toe_and_side_pct=bounds(100 * overlaps / bottom[:, None]),
                    target_local_xyz=bounds(selected) if case != "neutral" else None,
                    target_tilt_deg=bounds(tilt[..., {"inside": 2, "outside": 3}[case]].ravel())
                    if case != "neutral" else None,
                    heading_deg=bounds(angles.ravel()),
                )
    return results


def old_edges(path):
    results = {}
    for layout, entry in read_json(path)["layouts"].items():
        for trial in entry["trials"]:
            case = trial["case"] or "neutral"
            window, label = next(((trial[key], key) for key in ("edge_window", "terminal_comparison")
                                  if trial[key].get("representative_endpoint")), ({}, "none"))
            points = window.get("representative_endpoint", {}).get("endpoint_points", [])
            totals = np.zeros(6)
            for p in points:
                x, y, z = p["shoe_normalized"]
                if p["admissible"] and z <= -.8:
                    medial = x if trial["side"] == "left" else -x
                    toe = y >= .6
                    totals += p["normal_N"] * np.array([True, toe, medial >= .6, medial <= -.6,
                                                        toe and medial >= .6, toe and medial <= -.6])
            name = f"{layout}/{case}/{trial['requested_ankle_magnitude_deg']}/{trial['requested_hip_deg']}"
            tilt = window.get("ranges", {}).get("tilt_deg")
            target = {"toe": 0, "inside": 2, "outside": 3}.get(case)
            results[name] = dict(edge=trial["edge_pass"], tilted=trial["tilted_pass"], sample=label,
                                 target_tilt_deg=[x[target] for x in tilt] if tilt and target is not None else None,
                                 bottom_toe_medial_lateral_toeMed_toeLat_N=totals.tolist())
    return results


class RowAudit(NativeContactEnv):
    def __init__(self, cm, pose, vel):
        self.audit = {}
        super().__init__(cm, pose, vel)

    def _measure(self, d, time_s, active_eq, qvel):
        e = super()._measure(d, time_s, active_eq, qvel)
        cm, m = self.contact_model, self.model
        shoe, ledge = cm.limb_geoms[2], cm.hold_geoms[cm.source[2]]
        body, other = m.geom_bodyid[[shoe, ledge]]
        # Alternative derivation: body-origin twists, then transport both to the contact.
        velocities = np.stack((qvel, d.qvel), axis=1)
        jac = np.empty((2, 3, m.nv))
        twists = []
        for b in (body, other):
            mujoco.mj_jac(m, d, *jac, d.xpos[b], b)
            twists.append(np.transpose(jac @ velocities, (0, 2, 1)))
        local_axes = d.geom_xmat[shoe].reshape(3, 3)
        speed = np.zeros(2)
        all_loaded = 0.
        support_load = 0.
        rows = 0
        wrench = np.empty(6)
        for i, c in enumerate(d.contact):
            if {c.geom1, c.geom2} != {shoe, ledge} or not self._assembled(d, i, c):
                continue
            mujoco.mj_contactForce(m, d, i, wrench)
            if wrench[0] <= 0.:
                continue
            rows += 1
            frame = c.frame.reshape(3, 3)
            n = frame[0] * (1. if c.geom2 == shoe else -1.)
            v = [linear + np.cross(ang, c.pos - d.xpos[b]) for (linear, ang), b in zip(twists, (body, other))]
            tangential = np.linalg.norm((v[0] - v[1]) @ frame[1:].T, axis=1)
            all_loaded = max(all_loaded, tangential[0])
            if -cm.rules.max_penetration_m < c.dist <= 0.:
                speed = np.maximum(speed, tangential)
                if (min(local_axes[:, 2] @ n, cm.foot_normals[cm.source[2]] @ n) >= .9
                        and np.sum(np.abs(wrench[1:3]) / np.maximum(c.friction[:2], 1e-12)) <= wrench[0] + 1e-6):
                    support_load += wrench[0]
        self.audit[id(e)] = (speed[0], speed[1], all_loaded, support_load, rows)
        return e


def replay(root):
    report = read_json(root / "report.json")
    cm = build_contact_model(make_unified_layout(report["layout"]), Variant(report["variant"]))
    feet = (np.arange(2, 4), [cm.source[2], cm.destinations[3]])
    results = {}
    for case in ("reverse-short", "reverse-inboard"):
        folder = root / case
        result = read_json(folder / "result.json")
        reset = result["cold_reset"]
        assert hashlib.sha256((folder / "model.xml").read_bytes()).hexdigest() == cm.model_sha256
        env = RowAudit(cm, reset["qpos"], reset["qvel"])
        with trace(folder) as f:
            a = dict(f)
        check_digest(a, result["trace_sha256"])
        diagnostics = []
        for i, (ctrl, intent, target) in enumerate(zip(a["ctrl"], a["intent"], a["grip_target"])):
            env.audit.clear()
            r = env.step(ctrl, intent, target)
            epochs = (r.applied, r.endpoint, r.current)
            for key, actual in dict(qpos=env.data.qpos, qvel=env.data.qvel, time=env.data.time, anchors=env.model.eq_data,
                                    eq_active=env.data.eq_active, release_reason=r.release_reason, stamina=r.stamina,
                                    epoch_time_s=[e.time_s for e in epochs], foot_N=[e.contacts.normal_N[feet] for e in epochs],
                                    foot_slip_mps=[e.contacts.slip_mps[feet] for e in epochs],
                                    foot_support=[e.foot_support[feet[0] - 2, feet[1]] for e in epochs]).items():
                np.testing.assert_array_equal(actual, a[key][i], err_msg=f"{case} row {i}: {key}")
            diagnostics.append([env.audit[id(e)] for e in epochs])
        diag = np.asarray(diagnostics)
        np.testing.assert_allclose(diag[..., 0], a["foot_slip_mps"][..., 0], rtol=0., atol=1e-12)
        np.testing.assert_array_equal((diag[..., 2] <= .01) & (diag[..., 3] > 5.), a["foot_support"][..., 0])
        results[case] = dict(status=result["status"], intervals=len(diag), terminal_times_s=a["epoch_time_s"][-1].tolist(),
                             terminal_lf_support=a["foot_support"][-1, :, 0].tolist(),
                             peak_lf_slip_mmps=1000 * diag[..., 0].max(),
                             terminal_lf_load_N=a["foot_N"][-1, :, 0].tolist(),
                             terminal_lf_row_audit=np.round(diag[-1] * [1000, 1000, 1000, 1, 1], 9).tolist(),
                             max_wrong_applied_slip_error_mmps=1000 * np.abs(diag[:, 0, 0] - diag[:, 0, 1]).max(),
                             max_independent_slip_error_mps=np.abs(diag[..., 0] - a["foot_slip_mps"][..., 0]).max())
    return results


def speeds(outputs):
    paths = ["c-loaded-pose-motion-v1/compact_anchor/inside", "c-loaded-pose-motion-v1/compact_anchor/outside",
             "c-loaded-pose-motion-v1/compact_anchor/roll", "c-loaded-pose-motion-v1/slab/rise",
             "c-hand-motion-slab-retract-v1", "c-motion-goal-hand-final", "c-foot-motion-final/reverse-short",
             "c-foot-motion-final/reverse-inboard", "c-motion-goal-foot/reverse-short",
             "c-motion-support-cross-final/clearance-RF", "c-motion-free"]
    results = {}
    for path in paths:
        with trace(outputs / path) as a:
            if path == "c-motion-free":
                results[path] = read_json(outputs / path / "report.json")["observed"]
                continue
            clean, v = a["clean"], a["qvel"]
            ref, t = a["ref_rad"], a["time"]
            dt = np.median(np.diff(t))
            speed = np.column_stack([np.linalg.norm(v[:, :3], axis=1), np.linalg.norm(v[:, 3:6], axis=1),
                                     np.max(np.abs(v[:, 6:]), axis=1)])
            summary = dict(clean_endpoint_articulation_peak=speed[clean].max(axis=0).tolist(),
                           sampled_ref_rate_peak=np.abs(np.diff(ref, axis=0) / dt).max(),
                           sampled_ref_accel_peak=np.abs(np.diff(ref, n=2, axis=0) / dt**2).max())
            for key in ("sole_velocity_world_mps", "hand_velocity_mps"):
                if key in a:
                    summary[key + "_clean_peak"] = np.linalg.norm(a[key][clean], axis=-1).max()
            if path.endswith("/clearance-RF"):
                with np.load(outputs / path / "approach-audit.npz", allow_pickle=False) as branch:
                    n = len(branch["time"])
                    np.testing.assert_array_equal(branch["time"], t[-n:])
                    summary["branch_closest_point_clean_speed_peak_mps"] = branch["speed_mps"][clean[-n:]].max()
            results[path] = summary
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=Path(__file__).resolve().parents[1] / "outputs")
    parser.add_argument("section", choices=("edges", "replay", "speeds"))
    args = parser.parse_args()
    root = args.outputs
    if args.section == "edges":
        result = dict(packed_edges=edges(root / "c-loaded-pose-motion-v1"),
                      historical_sample=old_edges(root / "c-loaded-edging-control.json"))
    elif args.section == "replay":
        result = replay(root / "c-foot-motion-final")
    else:
        result = speeds(root)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
