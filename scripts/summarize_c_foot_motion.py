#!/usr/bin/env python3
"""Read frozen feedback traces; measure travel and settling without stepping physics."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np


def summarize(run):
    run = Path(run)
    reports = json.loads((run / "evaluation.json").read_text())
    report = next(r for r in reports if r["profile"]["mode"] == "positive")
    trace = report["trace_examples"]["positive-success"]
    trial = next(r for r in report["rows"] if r["world"] == trace["world"])
    example = run / trace["directory"]
    condition = json.loads((run / "environment.json").read_text())["contracts"]["environment"]
    model = mujoco.MjModel.from_xml_path(str(example / "model.xml"))
    data = mujoco.MjData(model)
    g = model.geom("right_foot_geom").id  # anatomical, even when the collider is a mesh
    with np.load(example / "unified-trace.npz", allow_pickle=False) as saved:
        time = saved["time"] - saved["time"][0]
        centers = []
        for pose in saved["qpos"]:
            data.qpos[:] = pose
            mujoco.mj_kinematics(model, data)
            centers.append(data.geom_xpos[g] - model.geom_size[g, 2]*data.geom_xmat[g].reshape(3, 3)[:, 2])
    centers = np.asarray(centers)
    # Same tread frame as the carrier, derived by the scene's canonical geometry.
    from boulder_v1.contact_geometry import canonical_geometry
    from boulder_v1.unified_layouts import make_unified_layout

    layout = make_unified_layout(condition["layout"])
    rot = np.asarray(canonical_geometry(layout.scene.region("right_foot_target")).foot_surface_frame.rotation)
    direction = np.array([-.113, -.055, .065])
    goal = centers[0] + rot @ (direction/np.linalg.norm(direction)*condition["motion_distance_m"])
    start = int(np.flatnonzero(np.linalg.norm(centers-centers[0], axis=1) >= .001)[0])
    arrived = int(np.flatnonzero(np.linalg.norm(centers-goal, axis=1) <= .01)[0])
    travel_time = float(time[arrived]-time[start])
    travel_distance = float(np.linalg.norm(np.diff(centers[start:arrived+1], axis=0), axis=1).sum())
    dwell = trial["episode_metrics"]["longest_task_window_s"]
    return dict(run=str(run), model=condition.get("shoe", "stock"), profile=condition.get("motion_profile", "cubic"),
        requested_m=condition["motion_distance_m"], requested_ramp_s=condition["motion_duration_s"],
        onset_s=float(time[start]), first_arrival_s=float(time[arrived]), travel_time_s=travel_time,
        travel_average_mps=travel_distance/travel_time if travel_time > 0 else None,
        settling_after_arrival_s=max(0., float(time[-1]-dwell-time[arrived])), dwell_s=dwell,
        completion_s=float(time[-1]), **{key: trial["episode_metrics"][key] for key in
            ("peak_limb_speed_mps", "peak_limb_m", "peak_foot_slip_mps", "absolute_work_j")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps([summarize(path) for path in args.run], indent=2))


if __name__ == "__main__":
    main()
