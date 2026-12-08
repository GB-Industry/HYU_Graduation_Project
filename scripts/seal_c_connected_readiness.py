#!/usr/bin/env python3
"""Validate and pin paired physical probe outcomes for a bounded operator route."""
import argparse
import json
from pathlib import Path

from scripts import run_c_connected_queue as queue
from scripts import run_c_transfer_queue as q


def seal(train, development, destination, route):
    banks = {}
    identity = None
    family = "improved_release" if route == "improved-release" else "connected"
    for split, path in zip(queue.BANKS, (train, development), strict=True):
        report = q.read(path)
        admission = report["admission"]
        bound = (admission["model_sha256"], admission["family"], admission["bank"])
        q.require(bound[1:] == (family, split) and report["optimizer_updates"] == 0
                  and report["clearance_control"] is True and report.get("return_attempt") is None,
                  "Wrong probe family, split or execution mode")
        q.require(identity in (None,bound[0]),"Readiness models differ")
        identity = bound[0]
        entry = dict(cases=admission["cases"])
        for mode,name in (("feedback","positive"),("hold","hold")):
            entry[name] = []
            for row in (r for r in report["episodes"] if r["mode"]==mode):
                m=row["metrics"]
                entry[name].append(dict(case_id=row["case"],complete=True,guard_failures=int(row["failure"]!=0),
                    phase_resets=int(m["phase_resets"]),success=row["success"],source_separated=bool(m["source_separated"]),
                    **{k:m[k] for k in ("full_reference_n","initial_source_n","source_normal_n","source_gap_m",
                                         "separated_dwell_s","destination_normal_n","destination_dwell_s")},
                    source_manifolds=int(m["source_manifolds"])))
        banks[split] = entry
    implementation={p:q.sha(q.REPO/p) for p in (*queue.SOURCE_FILES,*queue.CONNECTED_FILES)}
    receipt=dict(schema=1,route=route,backend="warp",implementation=implementation,training_interactions=0,optimizer_updates=0,
        carrier=dict(preset=queue.CONNECTED_PRESET,layout=queue.CONNECTED_LAYOUT,task="connected",family=family,
                     distribution="fixed",model_sha256=identity,action=dict(id="c_contact_aware_transfer_action_v1",size=40,active=40),
                     observation=dict(id="c_contact_aware_transfer_obs_v1",size=196)),banks=banks,
        evidence=[dict(path=str(path.resolve()),sha256=q.sha(path)) for path in (train,development)])
    queue.validate_readiness(receipt,route,implementation)
    with destination.open("x",encoding="utf-8") as f:
        json.dump(receipt,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train",type=Path,required=True)
    p.add_argument("--development",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--route",choices=("connected-pilot","improved-release"),required=True)
    a=p.parse_args()
    seal(a.train,a.development,a.output,a.route)
