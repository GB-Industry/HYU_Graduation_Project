#!/usr/bin/env python3
"""Render saved case-420 replay endpoints without re-simulating physics."""
import argparse
from pathlib import Path
from shutil import copyfile

import numpy as np

from scripts.render_unified_learning import render_run


def run(replay, output):
    output.mkdir(parents=True, exist_ok=False)
    with np.load(replay / "initial.npz", allow_pickle=False) as initial:
        anchors, flags = initial["anchors"][22], initial["eq_active"][22]
    for name, label in (("gaussian-3101", "Case 420 | frozen Gaussian seed 3101 | release"),
                        ("mean", "Case 420 | frozen mean | loaded tread slip")):
        source = output / name
        source.mkdir()
        copyfile(replay / "model.xml", source / "model.xml")
        with np.load(replay / f"{name}.npz", allow_pickle=False) as tape:
            # Original solved rows confirm both retained grips through the terminal
            # tick for these two profiles. Carry their initial anchors for playback.
            t, p = tape["time_s"], tape["metrics"]
            np.savez_compressed(source / "unified-trace.npz", qpos=tape["qpos"],time=t,
                anchors=np.broadcast_to(anchors,(len(t),*anchors.shape)),eq_active=np.broadcast_to(flags,(len(t),len(flags))),
                peak_support_slip_mps=p[:,8],source_load_n=p[:,4],source_gap_m=p[:,6],destination_normal_N=p[:,21],stable_s=p[:,19],
                foot_normal_N=p[:,[9,4]])
        render_run(source,output/f"{name}-1x.mp4",video=True,fps=25,label=label)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    run(a.replay,a.output)
