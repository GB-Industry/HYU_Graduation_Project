#!/usr/bin/env python3
"""Bounded read-only recovery analysis. No physics, actors or training."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT)]


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True);a=p.parse_args(argv)
    out=a.output.absolute()
    if out.parent!=ROOT/"outputs" or out.exists() or out!=out.resolve():p.error("Require a new direct outputs directory")
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    from scripts.run_reliability_tests import install_guards
    guards=install_guards()
    import numpy as np
    import psutil
    from boulder_v1.hybrid_options import HybridOptionLibrary,fingerprint
    from boulder_v1.native_skill_evidence import sha,conditioned_demonstrations,replay_reference,verify_git_sources
    from boulder_v1.target_control import FootTarget,foot_waypoints
    from scripts.local_learning import Supervisor
    start=time.monotonic();supervisor=Supervisor();supervisor.verify_old_accounts()
    ledger=ROOT/"outputs/macro2-local-learning-v3/ledger.sqlite3"
    if sha(ledger)!="0ce4bbd17fc79724ec9f9057c4ffc5674ee9d83896a7ab52391ba188e4d1f43a":raise RuntimeError("Closed v3 account changed")
    library=HybridOptionLibrary.load(ROOT);rows=[]
    for w in library.witnesses.values():
        arrays=w["arrays"];float32_infeasible=0
        for i in range(len(arrays["actions"])):
            if time.monotonic()-start>120 or psutil.Process().memory_info().rss>2*1024**3:raise RuntimeError("Nonphysical analysis bound")
            try:replay_reference(arrays["obs__reference_position"][i],arrays["obs__reference_velocity"][i],arrays["actions"][i],
                arrays["obs__joint_ranges"][i],w["config"]["dt"],round(arrays["elapsed_s"][i]/w["config"]["dt"]))
            except ValueError:float32_infeasible+=1
        options=[{k:v for k,v in o.items() if k not in ("terminal_before","terminal_after")} for o in w["options"]]
        first=options[0];goal=FootTarget(first["source"][2],first["target"])
        stationary=first["terminal"]|dict(target_hold=goal.source,source_separated=False,loading_s=0.,target_error_m=float(np.linalg.norm(first["target_displacement_m"])))
        wrong_target=first["terminal"]|dict(target_hold="right_foot_target")
        # A gauge origin at the initial END site suffices for transit-height math.
        lift,cross,_=foot_waypoints(np.zeros(3),np.array(first["target_displacement_m"]))
        current={path:sha(ROOT/path) for path in w["source_pins"] if path.startswith("src/boulder_v1/")}
        rows.append(dict(id=w["id"],domain=w["domain"],producer_git=w["producer_git"],files=w["files"],
            pinned_source_reproducibility=verify_git_sources(ROOT,w,deadline=start+120.),
            current_implementation_matches_historical=fingerprint(current)==fingerprint(w["source_pins"]),
            reference_reconstruction_error_f64=w["maximum_reference_reconstruction_error"],
            naive_observation_reference_replay_infeasible_rows=float32_infeasible,
            first_foot_positive=goal.assess(first["terminal"]),stationary_source_structural_negative=goal.assess(stationary),
            wrong_target_structural_negative=goal.assess(wrong_target),negative_scope="Counterfactual evidence predicates, NOT new zero-action physical execution",
            old_source_only_50mm_transit_below_destination_by_m=max(0.,first["target_displacement_m"][2]-.05),
            corrected_high_waypoint_z_m=float(lift[2]),options=options,
            recorded_effort=w["recorded_effort"],
            recorded_full_chain_wall_s=w["worker_wall_s"],option_throughput_per_hour=4*3600/w["worker_wall_s"]))
    out.mkdir(exist_ok=False)
    # These are partial, explicitly masked imitation labels, NOT current GPU-ABI
    # demonstrations or fresh qualification. Preserve episode-level separation.
    exports=[]
    for domain,split in (("BASE_2ms","train"),("BASE_1ms","validation")):
        w=library.witnesses[domain];data=conditioned_demonstrations(w)
        name="native-LF-"+split+".npz"
        with (out/name).open("xb") as stream:np.savez_compressed(stream,**{k:data[k] for k in ("observations","actions","action_label_mask","elapsed_s")})
        exports.append(dict(file=name,sha256=sha(out/name),split=split,layout=data["layout"],metadata=data["metadata"],
            rows=len(data["actions"]),full_action_BC_accepted=False,partial_joint_head_imitation_only=True))
    report=dict(schema="boulder_grounded_hierarchy_analysis_v1",base_commit="cf1fe59",Native_steps=0,GPU_execution=False,
        training=False,BC_optimizer_updates=0,guard_violations=guards.violations,elapsed_s=time.monotonic()-start,
        catalog_sha256=sha(ROOT/"configs/macro2_hybrid_options_v1.json"),library=library.readiness(),witnesses=rows,
        partial_imitation_exports=exports,real_zero_transfer_negative_found=False,
        real_zero_control_scope="Existing guide-free Native records are HOLD only; new same-candidate zero transfer control is pending authority",
        LL_ready_for_bounded_positive_negative_qualification=True,LL_ready_for_sustained_GPU_PPO=False,
        HL_development_independent_of_learned_LL=True,HL_planning_claim_ready=False,
        source_sha256={p:sha(ROOT/p) for p in ("src/boulder_v1/target_control.py","src/boulder_v1/native_skill_evidence.py",
            "src/boulder_v1/hybrid_options.py","src/boulder_v1/gpu_hierarchy.py","src/boulder_v1/static_state.py",
            "scripts/local_learning.py","scripts/analyze_grounded_hierarchy.py")})
    supervisor.verify_old_accounts()
    if sha(ledger)!="0ce4bbd17fc79724ec9f9057c4ffc5674ee9d83896a7ab52391ba188e4d1f43a" or guards.violations:raise RuntimeError("Historical preservation/nonphysical guard")
    with (out/"report.json").open("x") as stream:json.dump(report,stream,indent=2,allow_nan=False)
    print(json.dumps(dict(report=str(out/"report.json"),elapsed_s=report["elapsed_s"],library=report["library"],
        positive_witnesses=len(rows),partial_imitation_rows=[r["rows"] for r in exports],Native_steps=0,GPU_execution=False),indent=2))
    return 0


if __name__=="__main__":raise SystemExit(main())
