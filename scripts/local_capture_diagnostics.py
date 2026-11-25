#!/usr/bin/env python3
"""Read saved Reach20 Native/GPU evidence without running an engine or actor.

Default: the six corrected staged Native trials and both matched GPU batches.
Use --native-run DIR --native-only for a fresh Native run with exact PRE guards.
Set TRACK_A_CAPTURE_DIAGNOSTICS=1 on the Runner child to enable those records.
The endpoint conjunction is a snapshot, not a capture attempt or force admission.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "outputs/track-a-local-v1"
GPU = "20261124T100754Z-2c0bc45705d0"
SEEDS = (7717, 8819)
HOLD_ORDER = ("left_hand", "left_foot", "right_hand", "right_foot",
              "left_reach_target", "reach_target", "foot_target", "right_foot_target")
DISTANCE, SPEED, FACING, EPS = .001, .05, math.cos(math.pi / 6), 1e-12
LIMITS = dict(site_and_surface_distance_m=DISTANCE, relative_speed_m_s=SPEED,
              min_facing_cos=FACING, penetration_strictly_below_m=.001, grip_strictly_above=.5)


def _json(path):
    return json.loads(path.read_text())


def _num(value):
    return float(value) if type(value) in (int, float) and math.isfinite(value) else None


def capture_gates(sample):
    """Three-valued conjunction: known failure dominates missing measurements."""
    def test(key, predicate):
        v = _num(sample.get(key))
        return None if v is None else predicate(v)

    gates = dict(controller_distance=test("controller_distance_m", lambda x: 0 <= x <= DISTANCE),
        site_distance=test("site_distance_m", lambda x: 0 <= x <= DISTANCE + EPS),
        speed=test("relative_speed_m_s", lambda x: 0 <= x <= SPEED + EPS),
        facing=test("facing_cos", lambda x: x >= FACING),
        surface_gap_and_penetration=test("signed_target_gap_m", lambda x: -.001 < x <= DISTANCE + EPS),
        close_grip=test("grip", lambda x: x > .5), separated=sample.get("separated"),
        detached=None if sample.get("attached") is None else not sample["attached"])
    values = tuple(gates.values())
    return dict(gates, conjunction=False if False in values else None if None in values else True)


def _counts(rows):
    counts = {k: Counter() for k in capture_gates({})}
    for row in rows:
        for key, value in capture_gates(row).items():
            counts[key][value] += 1
    return {k: dict(pass_count=c[True], fail_count=c[False], unknown_count=c[None]) for k, c in counts.items()}


def summarize_samples(rows):
    def closest(samples):
        row = min((r for r in samples if r["controller_distance_m"] is not None),
                  key=lambda r: r["controller_distance_m"], default=None)
        return None if row is None else dict(row, gates=capture_gates(row))

    separated = [r for r in rows if r["separated"] is True and r["attached"] is False]
    near = [r for r in separated if r["controller_distance_m"] is not None
            and r["controller_distance_m"] <= DISTANCE]
    return dict(samples=len(rows), closest=closest(rows), closest_separated_detached=closest(separated),
        closest_with_close_grip=closest([r for r in separated if r.get("grip") is not None and r["grip"] > .5]),
        terminal=rows[-1] if rows else None, separated_detached_samples=len(separated),
        within_1mm_separated_detached_samples=len(near), within_1mm_gate_counts=_counts(near))


def _static_site(xml, hold):
    body = xml.find(f"./worldbody/body[@name='contact_{hold}']")
    if body is None or body.find("joint") is not None or body.find("freejoint") is not None:
        return None
    return body.find(f"site[@name='site_{hold}']")


def _common_facing(xml, source, target):
    # Generated H8 uses explicit, identical xyaxes for the two rigid world sites
    # and their bodies. Never transfer a scalar cosine across different normals.
    bodies = [xml.find(f"./worldbody/body[@name='contact_{h}']") for h in (source, target)]
    for nodes in (bodies, [_static_site(xml, h) for h in (source, target)]):
        axes = [tuple(map(float, n.get("xyaxes", "").split())) if n is not None else () for n in nodes]
        if len(axes[0]) != 6 or axes[0] != axes[1]:
            return False
    return True


def _native_endpoint(row, limb, index, target, same_facing, world_sites):
    end = row["endpoint"]
    distance = _num(end.get("target_distance_m"))
    geom = row.get("capture_endpoint")
    speed = facing = gap = None
    if geom is not None:
        speed, facing, gap = (geom.get(k) for k in ("relative_speed_m_s", "orientation", "signed_geom_distance_m"))
    else:
        hand = end["hands"][limb]["geometry"]
        target_intent = end["current_intent"][limb] == target
        if world_sites or target_intent:
            speed = hand.get("relative_speed_m_s")  # Both historical hold Jacobians are zero.
        if same_facing or target_intent:
            facing = hand.get("orientation")
        if "hold_gaps_m" in end:
            gap = end["hold_gaps_m"][index][HOLD_ORDER.index(target)]
        elif target_intent:
            gap = hand.get("signed_geom_distance_m")
    return dict(task_s=(row["task_interval_index"] + 1) * .002, native_s=row["native_end_s"],
        interval=row["interval_index"], controller_distance_m=distance,
        site_distance_m=distance if geom is None else geom["gap_m"], relative_speed_m_s=_num(speed),
        facing_cos=_num(facing), signed_target_gap_m=_num(gap), grip=_num(row["commands"][8]),
        separated=row.get("released"), attached=end["hand_active_counts"][index] > 0,
        target_attached=end["current_intent"][limb] == target and end["hand_active_counts"][index] == 1)


def native_run(run):
    report = _json(run / "qualification.json")
    task = report["task"]
    limb, target = task["moving_limb"], task["target_hold"]
    index = ("LEFT_HAND", "RIGHT_HAND").index(limb)
    source = task["source_contacts"][limb]
    xml_bytes = (run / "model.xml").read_bytes()
    if hashlib.sha256(xml_bytes).hexdigest() != report["model_sha256"]:
        raise ValueError("Native model hash mismatch")
    xml = ET.fromstring(xml_bytes)
    world_sites = all(_static_site(xml, h) is not None for h in (source, target))
    same_facing = world_sites and _common_facing(xml, source, target)
    rows, pres, attempt_rows, attachment_changes = [], [], [], []
    peak_landing = peak_stable = 0.
    with (run / "native-samples.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("stage") != "task":
                continue
            if "endpoint" in row:
                end = _native_endpoint(row, limb, index, target, same_facing, world_sites)
                was_attached = bool(rows and rows[-1]["target_attached"])
                if end["target_attached"] != was_attached:
                    attachment_changes.append(dict(task_s=end["task_s"], interval=end["interval"],
                        target_attached=end["target_attached"], grip=end["grip"],
                        landing_window_s=row.get("landing_window_s"), stable_window_s=row.get("task_window_s")))
                peak_landing = max(peak_landing, row.get("landing_window_s", 0.))
                peak_stable = max(peak_stable, row.get("task_window_s", 0.))
                rows.append(end)
            if (pre := row.get("capture_pre")) is not None:
                sample = dict(task_s=row["task_interval_index"] * .002, native_s=row["native_start_s"],
                    interval=row["interval_index"], controller_distance_m=pre["controller_distance_m"],
                    site_distance_m=pre["gap_m"], relative_speed_m_s=pre["relative_speed_m_s"],
                    facing_cos=pre["orientation"], signed_target_gap_m=pre["signed_geom_distance_m"],
                    **{k: pre[k] for k in ("grip", "separated", "attached")})
                pres.append(sample)
                if pre["attempted"]:
                    attempt_rows.append(dict(sample, gates=capture_gates(sample),
                        **{k: pre.get(k) for k in ("accepted", "rejection", "initial_reaction_N")}))
    return dict(run=str(run), task=task, horizon_s=report["horizon_s"], candidate=report["candidate"],
        start_id=report["start_id"], seed=report["policy_sampling_seed"], status=report["status"],
        physical_valid=report["physical_valid"], task_success=report["task_success"],
        checkpoint=report["policy_source"], bank_sha256=report["policy_info"]["bank_source"]["sha256"],
        stop_reason=report["stop_reason"], native_intervals=report["native_intervals"],
        first_separated_s=next((s["task_s"] for s in rows if s["separated"]), None),
        first_target_attachment_s=next((s["task_s"] for s in rows if s["target_attached"]), None),
        target_attachment_changes=attachment_changes, peak_landing_window_s=peak_landing,
        peak_task_window_s=peak_stable,
        endpoint=summarize_samples(rows), exact_pre=summarize_samples(pres), actual_attempts=attempt_rows,
        historical_endpoint_facing_transferable=same_facing, historical_endpoint_speed_transferable=world_sites)


def gpu_batch(directory, seed, task):
    limb = ("LEFT_HAND", "RIGHT_HAND").index(task["moving_limb"])
    name = f"frozen-gaussian-{seed}"
    report = _json(directory / (name + ".json"))
    xml = ET.parse(directory / "model.xml").getroot()
    eq = list(xml.find("equality"))
    prefix = "grasp_" + task["moving_limb"].lower() + "_"
    selected_eq = [i for i, e in enumerate(eq) if e.get("name", "").startswith(prefix)]
    target_eq, = [i for i in selected_eq if eq[i].get("name") == prefix + task["target_hold"]]
    result = []
    with np.load(directory / (name + "-traces.npz"), allow_pickle=False) as z:
        time, done, active = z["time_s"], z["done"], z["eq_active"]
        distance, applied = z["metric_target_distance_m"], z["metric_applied_target_distance_m"]
        separated, action, incoming = z["metric_source_separated"], z["action"], z["metric_raw_action"]
        for end in report["rows"]:
            w = end["world"]
            stop = next(iter(np.flatnonzero(done[:, w])), len(time) - 1)
            rows = [dict(task_s=float(time[i]), sample_index=i,
                controller_distance_m=float(distance[i, w]), site_distance_m=float(distance[i, w]),
                incoming_applied_site_distance_m=float(applied[i, w]), incoming_grip=float(incoming[i, w, 8]),
                grip=None if done[i, w] or i == len(time) - 1 else float(action[i, w, 8]),
                separated=bool(separated[i, w]), attached=bool(active[i, w, selected_eq].any()),
                target_attached=bool(active[i, w, target_eq])) for i in range(1, stop + 1)]  # t=0 metrics are placeholders.
            result.append(dict({k: end[k] for k in ("world", "start_index", "start_id", "task_success",
                "physical_valid", "failure")}, first_separated_s=next((s["task_s"] for s in rows if s["separated"]), None),
                first_target_attachment_s=next((s["task_s"] for s in rows if s["target_attached"]), None),
                endpoint=summarize_samples(rows)))
    return dict(seed=report["profile"]["seed"], checkpoint=report["checkpoint"], horizon_s=report["horizon_s"], worlds=result)


def analyze(local=LOCAL, runs=None, gpu=None, *, native_only=False):
    if runs is None:
        index = _json(local / "index.json")
        runs = [local / Path(index[f"native-reach-staged20-gaussian-{seed}-{i}"]["run_dir"]).name
                for seed in SEEDS for i in range(3)]
    native = [native_run(p) for p in runs]
    batches = []
    if not native_only:
        gpu = gpu or local / GPU
        env = _json(gpu / "environment.json")
        for seed in sorted({r["seed"] for r in native}):
            batch = gpu_batch(gpu, seed, env["task"])
            for row in (r for r in native if r["seed"] == seed):
                if (row["task"] != env["task"] or row["bank_sha256"] != env["bank_sha256"]
                        or row["horizon_s"] != batch["horizon_s"] or seed != batch["seed"]
                        or row["checkpoint"]["state_sha256"] != batch["checkpoint"]["state_sha256"]):
                    raise ValueError("Native/GPU task, bank, horizon, sampling seed or checkpoint mismatch")
                row["matched_gpu_worlds"] = [w["world"] for w in batch["worlds"]
                    if w["start_index"] == row["candidate"] and w["start_id"] == row["start_id"]]
                if not row["matched_gpu_worlds"]:
                    raise ValueError("No matching GPU cold start")
            batches.append(batch)
    return dict(schema="local_reach20_capture_diagnostics_v1", limits=LIMITS, native=native, gpu=batches,
        scope="Recorded samples only. Native END grip is the command held over the incoming 2ms interval. "
              "GPU snapshot grip is outgoing; incoming grip and applied distance are context, not PRE gate evidence. "
              "Only fresh Native PRE records measure the actual gate; force admission is the manager's observed result. "
              "GPU logs omit target speed/facing/geometry gap. Native compact historical rows omit target surface gap. "
              "Matched cold starts/checkpoint/seed do not imply matched RNG draws or settled states.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, default=LOCAL)
    parser.add_argument("--native-run", action="append", type=Path)
    parser.add_argument("--native-only", action="store_true")
    parser.add_argument("--gpu", type=Path)
    parser.add_argument("--output", type=Path, help="New JSON file; otherwise stdout")
    a = parser.parse_args(argv)
    value = json.dumps(analyze(a.local, a.native_run, a.gpu, native_only=a.native_only), indent=2, allow_nan=False)
    if a.output is None:
        print(value)
    else:
        with a.output.open("x") as stream:
            stream.write(value + "\n")


if __name__ == "__main__":
    main()
