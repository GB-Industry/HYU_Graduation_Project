#!/usr/bin/env python3
"""Runner child: fresh torque-only Native H8 static sole probes, not foot skills.

Use `_work --output {output}` under local_training_runner.Runner. Each case
keeps its qualification/trace even on failure. No model/contact parameter changes.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import threading
import time

import numpy as np

from scripts import contact_task_native as native

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/macro2-research-mode-v2/6d5ec43f78c1483a843f015e76df2457/bank.json"
CASES = ("flat", "toe", "inside", "outside")
SIDE = {"inside": "medial", "outside": "lateral"}
HORIZON_S = 1.
WINDOW_S = .5


def toe_frame(center, rotation, half_size, degrees):
    """Pitch down at shoe-local +Y, preserving the cold box's bottom plane."""
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    tipped = rotation @ np.array([[1., 0., 0.], [0., c, s], [0., -s, c]])
    offset = half_size[1] * s + half_size[2] * (c - 1.)
    return center + rotation[:, 2] * offset, tipped


def foot_sample(contacts, center, rotation, half_size, limb, region):
    """Reuse the H8 bottom (z<=-.8) and signed outer band (>=.6) conventions.

    Band weights are admissible, assigned-hold normal loads, not contact counts.
    Raw contacts retain rejected and off-hold points as well.
    """
    pts = np.asarray([p.point for p in contacts], float).reshape(-1, 3)
    local = ((pts - center) @ rotation) / half_size
    weights = np.array([p.normal_force if p.admissible and p.region_id == region and p.normal_force > 0
                        else 0. for p in contacts])
    weights = np.where(local[:, 2] <= -.8, weights, 0.)
    load = float(weights.sum())
    medial_x = (1 if limb == "LEFT_FOOT" else -1) * local[:, 0]
    axes = dict(toe=local[:, 1], heel=-local[:, 1], medial=medial_x, lateral=-medial_x)
    return dict(sole_load_N=load,
        band_fraction={k: float(weights[x >= .6].sum() / load) if load else 0. for k, x in axes.items()},
        band_centroid={k: float(weights @ x / load) if load else 0. for k, x in axes.items()},
        contacts=[dict(asdict(p), normalized_shoe_local=xyz.tolist(), sole_weight_N=float(w))
                  for p, xyz, w in zip(contacts, local, weights)])


def sole_observer(source_contacts):
    def observe(model, data, sample):
        weight = float(model.body_subtreemass[model.body("climber_root").id] * np.linalg.norm(model.opt.gravity))
        result = {}
        for i, limb in enumerate(native.LIMBS[2:], 2):
            shoe = model.geom(limb.lower() + "_geom")
            foot = sample["feet"][limb]["sensor"]  # Limb is a str Enum.
            region = source_contacts[limb]
            measured = foot_sample(foot.contacts, data.geom_xpos[shoe.id],
                data.geom_xmat[shoe.id].reshape(3, 3), shoe.size, limb, region)
            measured.update(body_weight_N=weight, support_regions=foot.support_regions,
                support_valid=bool(sample["support_valid"][i]) and foot.support_regions == (region,),
                slip_m_s=foot.tangential_speed, friction_utilization=foot.friction_utilization,
                friction_valid=foot.measurement_valid and all(p.admissible and p.friction_utilization <= 1. + 1e-6
                    for p in foot.contacts if p.normal_force > native.FORCE_TOLERANCE),
                force_world_N=sample["external_world_on_actor_N"][i])
            result[limb] = measured
        return result
    return observe


def sample_qualifies(foot, case):
    band = SIDE.get(case, case)
    return bool(foot and foot["support_valid"] and foot["friction_valid"]
        and 0 <= foot["slip_m_s"] <= .01 and foot["sole_load_N"] >= .15 * foot["body_weight_N"]
        and (case == "flat" or foot["band_fraction"][band] >= .70 and foot["band_centroid"][band] >= .50))


def summarize(rows, report, limb, case):
    streak, longest, previous = [], 0, None
    preparation, task, last = 0, 0, None
    for row in rows:
        if not row.get("integrated") or not all("sole_probe" in row.get(e, {}) for e in ("applied", "endpoint")):
            streak = []
            continue
        last = row
        if row.get("stage") != "task":
            preparation += 1
            continue
        task += 1
        i = row["interval_index"]
        if previous is not None and i != previous + 1:
            streak = []
        previous = i
        if (row.get("ready") is not True or row.get("stop_reason")
                or not all(sample_qualifies(row[e]["sole_probe"].get(limb), case) for e in ("applied", "endpoint"))):
            streak = []
            continue
        streak.append(row)
        longest = max(longest, len(streak))
    elapsed = max(0, len(streak) - 1) * native.DT
    qualified = bool(report.get("physical_valid") and report.get("task_success") and elapsed >= WINDOW_S)
    summary = dict(qualified=qualified, preparation_pairs=preparation, task_pairs=task,
        final_window_samples=len(streak), final_window_s=elapsed,
        longest_task_window_s=max(0, longest - 1) * native.DT)
    if last is not None:
        summary["last_measured"] = dict(interval=last["interval_index"], stage=last["stage"],
            motor_applied_torque_Nm=last["motor_applied_torque_Nm"],
            **{e: last[e]["sole_probe"] for e in ("applied", "endpoint")})
    if streak:
        summary["final_window_intervals"] = [streak[0]["interval_index"], streak[-1]["interval_index"]]
        summary["final_window_peak_abs_motor_torque_Nm"] = np.max(np.abs(
            [r["motor_applied_torque_Nm"] for r in streak]), axis=0).tolist()
        results = {}
        for epoch in ("applied", "endpoint"):
            results[epoch] = {}
            for foot in native.LIMBS[2:]:
                measured = [r[epoch]["sole_probe"][foot] for r in streak]
                loads = [x["sole_load_N"] for x in measured]
                forces = np.array([x["force_world_N"] for x in measured])
                friction = [p["friction"] for x in measured for p in x.get("contacts", ())
                            if p["sole_weight_N"] > 0]
                results[epoch][foot] = dict(sole_load_range_N=[min(loads), max(loads)],
                    max_slip_m_s=max(x["slip_m_s"] for x in measured),
                    max_friction_utilization=max(x["friction_utilization"] for x in measured),
                    sole_contact_friction_range=[min(friction), max(friction)] if friction else None,
                    mean_force_world_N=forces.mean(axis=0).tolist(),
                    peak_resultant_N=float(np.linalg.norm(forces, axis=1).max()),
                    support_regions=sorted({r for x in measured for r in x["support_regions"]}),
                    min_band_fraction={k: min(x["band_fraction"][k] for x in measured)
                                       for k in ("toe", "heel", "medial", "lateral")})
        summary["final_window_metrics"] = results
    return summary


class ProbeLimit:
    """Small author counter; Runner alone owns the wall deadline/ledger."""
    def __init__(self, seconds, cancelled):
        self.deadline = time.monotonic() + seconds
        self.cancelled = cancelled
        self.calls = 0

    def remaining(self):
        return self.deadline - time.monotonic()

    def check(self):
        if self.cancelled() or self.remaining() <= 0:
            raise TimeoutError("Local sole probe interrupted or reached its case time cap")

    def charge(self, counter):
        self.check()
        if counter != "optimizer_updates" or self.calls >= 6:
            raise ValueError("Exhausted single-probe author plan (one IK and at most five admission charges)")
        self.calls += 1


def _toe_start(edge, source, candidate, limb, degrees, limit):
    limit.check()
    model, _, scene, profile, _, _ = edge._source_fixture(source)
    b = edge._backend()
    seed = np.asarray(source["starts"][candidate]["qpos"], float)
    root, frames = b.reference_frames(model, seed)
    cold = b.data(model)
    cold.qpos[:] = seed
    b.kinematics(model, cold)
    shoe = cold.geom(limb.lower() + "_geom")
    center, rotation = toe_frame(shoe.xpos, shoe.xmat.reshape(3, 3), model.geom(shoe.id).size, degrees)
    frames[edge.Limb(limb)] = edge.Frame(tuple(center + rotation @ edge.END_FROM_GEOM), tuple(map(tuple, rotation)))
    waist = {name: float(seed[model.joint(name).qposadr[0]]) for name in ("waist_yaw", "waist_pitch", "waist_roll")}
    limit.charge("optimizer_updates")
    solved = b.solve(model, scene, profile, seed.copy(), dict(scene.start_configuration),
        root_target=root, waist_target=waist, support_frames=frames, max_iterations=64, tolerance=1e-6)
    if not solved.converged:
        raise ValueError("Toe geometry reference rejected: " + solved.reason)
    limit.charge("optimizer_updates")
    start = b.admit_pose(model, scene, profile, np.asarray(solved.qpos),
        before_optimizer=lambda: limit.charge("optimizer_updates"))
    return dict(start, id=f"toe_{limb.lower()}_{degrees}", physical_qualified=False)


def run(source_path, output, cases, limb, candidate, degrees, case_s, cancelled):
    # Lazy: parsing and pure measurement tests never need the MuJoCo backend.
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    from boulder_v1 import contact_task_edge as edge
    source_bytes = source_path.read_bytes()
    source = json.loads(source_bytes)
    if any(k in source for k in ("edge_probe", "contact_variant", "contact_adoption")):
        raise ValueError("Require an original unmodified H8 source bank")
    if not 0 <= candidate < len(source["starts"]):
        raise ValueError("Invalid original cold source candidate")
    ids = source["starts"][candidate]["contacts"]
    task = dict(schema="contact_task_v1", id="local_sole_probe_rest", operation="rest", moving_limb=None,
        source_contacts=ids, required_during=list(native.LIMBS), desired_after=ids, root_region=None,
        desired_force_ratio=1., stable_window_s=WINDOW_S, target_hold=None, target_landing_required=False,
        target_tolerance_m=.01, context={})
    common = dict(source=str(source_path), source_sha256=hashlib.sha256(source_bytes).hexdigest(),
        model_sha256=source["model_xml_sha256"], limb=limb, candidate=candidate, requested_degrees=degrees,
        preparation_s=2.5, task_horizon_s=HORIZON_S, dt_s=native.DT, actuator_order=
        "compiled model.xml joint-motor order (same as native motor_applied_torque_Nm)")
    results = []
    for case in cases:
        folder = output / case
        folder.mkdir(exist_ok=False)
        limit = ProbeLimit(case_s, cancelled)
        bank, start = source, None
        stage = "authoring"
        try:
            if case in SIDE:
                bank = edge.author_bank(dict(mode="pose_opt", operation="edge_author", candidate=candidate,
                    probe_limb="LF" if limb == "LEFT_FOOT" else "RF", edge_side=SIDE[case], edge_roll_deg=degrees),
                    limit, source)
                native._write(folder / "authored-bank.json", bank)
            elif case == "toe":
                start = _toe_start(edge, source, candidate, limb, degrees, limit)
                native._write(folder / "authored-start.json", start)
            limit.check()
            stage = "physical"
            report = native.run_physical(bank, task, folder, candidate=0 if case in SIDE else candidate,
                controller="task_space", horizon_s=HORIZON_S, control="zero", rest_start=start,
                sole_observer=sole_observer(ids), runtime_s=limit.remaining(), cancel_check=cancelled)
            with (folder / "native-samples.jsonl").open() as stream:
                readout = summarize(map(json.loads, stream), report, limb, case)
            result = dict(status=report["status"], reason=report["stop_reason"],
                physical_valid=report["physical_valid"], native_intervals=report["native_intervals"], **readout)
        except (ValueError, TimeoutError, FloatingPointError, np.linalg.LinAlgError) as exc:
            result = dict(status="INCOMPLETE" if isinstance(exc, TimeoutError) else
                "AUTHORED_POSE_REJECTED" if stage == "authoring" else "PHYSICAL_START_ERROR",
                reason=str(exc), qualified=False, native_intervals=0 if stage == "authoring" else None)
        result.update(case=case, author_charges=limit.calls, folder=str(folder))
        native._write(folder / "foot-probe.json", dict(common, **result))
        results.append(result)
        if cancelled():
            break
    summary = dict(common, schema="local_h8_sole_probe_v1", cases=results,
        complete=len(results) == len(cases) and not cancelled()
        and not any(r["status"] in ("CANCELLED", "RUNTIME_LIMIT", "INCOMPLETE") for r in results),
        scope="Fixed-start static support only. Task windows require both Native solves, ready all-four support, "
              "0.15 BW qualified bottom load and the specified toe or side band. No fallback or promotion. "
              "APPLIED uses the interval solver contact geometry and Native recorded velocity convention.")
    native._write(output / "foot-probes.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("_work",))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--bank", type=Path, default=SOURCE)
    parser.add_argument("--probe", action="append", choices=CASES, help="Repeat; default flat, toe, inside, outside")
    parser.add_argument("--limb", choices=("LF", "RF"), default="RF")
    parser.add_argument("--candidate", type=int, default=0)
    parser.add_argument("--degrees", type=int, choices=(3, 5, 8), default=3)
    parser.add_argument("--case-s", type=float, default=100.)
    a = parser.parse_args(argv)
    output, cases = a.output.resolve(), a.probe or CASES
    if (not os.environ.get("TRACK_A_RUN_DIR") or output != Path(os.environ["TRACK_A_RUN_DIR"]).resolve()
            or not (output / "run.json").is_file() or (output / "foot-probes.json").exists()
            or len(set(cases)) != len(cases) or not math.isfinite(a.case_s) or not 0 < a.case_s <= 180):
        parser.error("Require a fresh Runner output, unique cases and a positive per-case cap <=180s")
    cancelled = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGUSR1):
        signal.signal(sig, lambda *_: cancelled.set())
    value = run(a.bank, output, cases, {"LF": "LEFT_FOOT", "RF": "RIGHT_FOOT"}[a.limb],
                a.candidate, a.degrees, a.case_s, cancelled.is_set)
    print(json.dumps({r["case"]: [r["status"], r["qualified"]] for r in value["cases"]}))
    return 0 if value["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
