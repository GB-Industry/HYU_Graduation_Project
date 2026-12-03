#!/usr/bin/env python3
"""Native CPU RF forefoot side-load contrast on the pointed active-toe setup."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import probe_c_active_toe as active
else:
    import probe_c_active_toe as active


ARCHIVE = Path("outputs/c-active-toe-native-evidence")
ROLL = "right_ankle_roll"
EDGE_X_M = .022  # Retained box coordinates, as in the isolated toe-support probe.
MIN_SIDE_SHARE = .70
SIDES = ("medial", "lateral")
BIASES = (-5., 5.)  # +Y roll hinge: negative lowers RF medial (-X), positive lowers lateral.


def rf_bands(a):
    """Per frame/epoch RF loads: total, toe, toe-medial, toe-lateral."""
    np.testing.assert_array_equal(a["epoch"], active.EPOCHS)
    columns = list(a["source_row_columns"])
    assembled, normal, x, y = [columns.index(c) for c in ("assembled", "normal_N", "box_x_m", "box_y_m")]
    raw = a["source_rows"]
    spans = a["row_spans"][:, :, 1]  # LF, RF packed separately
    bands = np.zeros((*spans.shape[:2], 4))
    for k, span in enumerate(spans):
        for e, (start, end) in enumerate(span):
            rows = raw[start:end]
            rows = rows[(rows[:, assembled] == 1) & (rows[:, normal] > active.toe.FORCE_TOLERANCE)]
            fn = rows[:, normal]
            toe = rows[:, y] >= active.toe.TOE_Y_M
            bands[k, e] = (fn.sum(), fn[toe].sum(), fn[toe & (rows[:, x] <= -EDGE_X_M)].sum(),
                           fn[toe & (rows[:, x] >= EDGE_X_M)].sum())
    np.testing.assert_allclose(bands[:, :, :2], np.stack((a["foot_normal_N"][:, :, 1],
                                                        a["foot_toe_N"][:, :, 1]), axis=-1), rtol=0, atol=1e-10)
    return bands


def audit(a, result, dt, bands):
    rest = round(active.toe.REST_S / dt)
    end = rest + round(active.POST_S / dt)
    tail = round(active.HOLD_S / dt)
    roll = list(a["motor_joint_names"]).index(ROLL)
    clean = np.flatnonzero(a["clean"][rest+1:]) + rest + 1
    full = (result["status"] == "complete" and result["settle_qualified"] and len(a["time"]) == end + 1
            and a["clean"][1:].all())
    total = bands[:, :, 0]
    share = np.divide(bands[:, :, 2:], total[:, :, None], out=np.zeros_like(bands[:, :, 2:]),
                      where=total[:, :, None] > 0)

    def sample(k, e):
        start, end_row = a["row_spans"][k, e, 1]
        return dict(tick=int(k), epoch=active.EPOCHS[e], solve_s=float(a["epoch_time_s"][k, e]),
                    endpoint_s=float(a["time"][k]), clean=bool(a["clean"][k]),
                    total_toe_medial_lateral_N=bands[k, e].tolist(), medial_lateral_share=share[k, e].tolist(),
                    rf_owner_support=bool(a["foot_support"][k, e, 1]),
                    rf_owner_slip_mps=float(a["foot_owner_slip_mps"][k, e, 1]),
                    rf_raw_slip_mps=float(a["foot_slip_mps"][k, e, 1]),
                    rf_roll_deg=float(np.rad2deg(a["motor_angle_rad"][k, e, roll])),
                    rf_rows=a["source_rows"][start:end_row].tolist())

    def window(ks):
        if not len(ks):
            return None
        sl = share[ks]
        # Each tick counts once and must meet the gate in all three solves.
        return dict(ticks=len(ks), first_endpoint_s=float(a["time"][ks[0]]),
                    last_endpoint_s=float(a["time"][ks[-1]]), min_rf_normal_N=float(total[ks].min()),
                    peak_both_feet_raw_slip_mps=float(a["foot_slip_mps"][ks].max()),
                    median_total_toe_medial_lateral_N=np.median(bands[ks], axis=(0, 1)).tolist(),
                    min_medial_lateral_share=sl.min(axis=(0, 1)).tolist(),
                    median_medial_lateral_share=np.median(sl, axis=(0, 1)).tolist(),
                    max_medial_lateral_share=sl.max(axis=(0, 1)).tolist(),
                    dominant_ticks=((sl >= MIN_SIDE_SHARE) & (total[ks, :, None] > active.MIN_FOOT_LOAD))
                    .all(axis=1).sum(axis=0).tolist(),
                    median_rf_roll_deg=float(np.rad2deg(np.median(a["motor_angle_rad"][ks, :, roll]))))

    peaks = {}
    for i, side in enumerate(SIDES):
        if len(clean):
            j, e = np.unravel_index(share[clean, :, i].argmax(), share[clean, :, i].shape)
            peaks[side] = sample(clean[j], e)
    return dict(full_guarded_horizon=bool(full), clean_post_settle=window(clean),
                final_hold=window(np.arange(end-tail+1, end+1)) if full else None,
                clean_peak_share_samples=peaks, terminal=[sample(len(a["time"])-1, e) for e in range(len(active.EPOCHS))])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new artifact directory (parent must exist)")
    parser.add_argument("--archive", type=Path, default=ARCHIVE, help="existing Native active-toe evidence")
    parser.add_argument("--audit-only", action="store_true", help="reduce archived raw rows without simulating")
    args = parser.parse_args()
    parent_report = json.loads((args.archive / "report.json").read_text())
    dt = parent_report["dt_s"]
    rest = round(active.toe.REST_S / dt)
    report = dict(backend="MuJoCo Native CPU", mujoco=active.mj.__version__, dt_s=dt,
                  model_sha256=parent_report["model_sha256"], archive=str(args.archive),
                  side_order=SIDES, epochs=active.EPOCHS, source_row_columns=active.ROW_COLUMNS,
                  gates=dict(toe_y_m=active.toe.TOE_Y_M, side_abs_x_m=EDGE_X_M, min_target_share=MIN_SIDE_SHARE,
                             normal_denominator="all assembled RF source normals above force tolerance, no z cut",
                             slip_mps=active.toe.MAX_SLIP_SPEED, min_owner_support_N=active.MIN_FOOT_LOAD,
                             final_hold_s=active.HOLD_S, require_full_guarded_horizon_and_active_press=True),
                  archive_audit={}, cases={})
    args.out.mkdir()
    report_path = args.out / "report.json"
    controls = {}
    for name, result in parent_report["cases"].items():
        with np.load(args.archive / result["trace"], allow_pickle=False) as trace:
            bands = rf_bands(trace)
            report["archive_audit"][name] = dict(trace=result["trace"], status=result["status"],
                failure=result.get("failure"), **audit(trace, result, dt, bands))
            if name in ("passive", "ankle-9") and not args.audit_only:
                controls[name] = dict(trace)
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if args.audit_only:
        return

    cm, pose, ff, ik = active.pointed_setup()
    report["pointed_ik"] = ik
    if cm.model_sha256 != report["model_sha256"] or cm.native.opt.timestep != dt:
        raise ValueError("Pointed setup no longer matches the archived controls")
    press = active.CASES["ankle-9"]
    base = active.command_tape(cm, pose, ff, press)
    for name in controls:
        result = parent_report["cases"][name]
        plan = base if name == "ankle-9" else active.command_tape(cm, pose, ff, active.CASES[name])
        with np.load(args.archive / result["tape"], allow_pickle=False) as saved:
            if saved["model_sha256"].item() != cm.model_sha256:
                raise ValueError(f"{name}: archived tape model mismatch")
            for field in active.TAPE_FIELDS:
                np.testing.assert_array_equal(saved[field], plan[field], err_msg=f"{name}: {field}")
            np.testing.assert_array_equal(saved["executed_ctrl"], controls[name]["ctrl"][1:])
            np.testing.assert_array_equal(saved["executed_clean"], controls[name]["clean"][1:])

    control = report["archive_audit"]["ankle-9"]["final_hold"]
    if control is None:
        raise ValueError("Archived ankle-9 baseline has no full guarded hold")
    for side, offset in zip(SIDES, BIASES):
        name = f"ankle-9-{side}"
        tape = dict(base, reference_rad=base["reference_rad"].copy())
        j = active.toe.MotorMap.from_model(cm.native).names.index(ROLL)
        tape["reference_rad"][:, j] += tape["blend"] * np.deg2rad(offset)
        a, result = active.trial(cm, pose, tape)
        n = min(len(a["time"]), rest + 1)
        for key in ("time", "qpos", "qvel", "ctrl", "anchors", "eq_active", "clean"):
            np.testing.assert_array_equal(a[key][:n], controls["ankle-9"][key][:n], err_msg=key)
        side_result = audit(a, result, dt, rf_bands(a))
        matched = active.compare(a, controls["passive"], press, dt)
        hold = side_result["final_hold"]
        i = SIDES.index(side)
        dominant = hold is not None and hold["dominant_ticks"][i] == hold["ticks"]
        result.update(active.write_case(args.out / name, cm, tape, a),
                      target=side, reference_offset_deg={**dict(zip(active.JOINTS, press.deg)), ROLL: offset},
                      archive_settle_prefix_exact=True, matched_vs_passive=matched, side_load=side_result,
                      target_dominant_full_hold=dominant,
                      qualified=bool(dominant and matched and matched["active_press_demonstrated"]))
        if hold is not None:
            result["hold_delta_vs_ankle9"] = dict(
                target_share=hold["median_medial_lateral_share"][i] - control["median_medial_lateral_share"][i],
                target_N=hold["median_total_toe_medial_lateral_N"][i+2] - control["median_total_toe_medial_lateral_N"][i+2],
                rf_roll_deg=hold["median_rf_roll_deg"] - control["median_rf_roll_deg"])
        report["cases"][name] = result
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(f"{name}: {result['status']} ({result['steps']} ticks), qualified={result['qualified']}", flush=True)


if __name__ == "__main__":
    main()
