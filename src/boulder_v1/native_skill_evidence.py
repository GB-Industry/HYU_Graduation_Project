"""Read-only Native causal evidence. No physics, IK, GPU or policy execution."""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

from .target_control import FootTarget,pack_target_observation

CAPABILITIES=("torso_length","shoulder_width","hip_width","upper_arm_length","forearm_length",
    "thigh_length","shin_length","mass_scale","rom_scale","strength_scale","grip_capacity","grip_fatigue_rate","grip_recovery_rate")
LIMBS=("LEFT_HAND","RIGHT_HAND","LEFT_FOOT","RIGHT_FOOT")
SOURCE=("left_hand","right_hand","left_foot","right_foot")
ROUTE=((2,"foot_target"),(1,"reach_target"),(3,"right_foot_target"),(0,"left_reach_target"))


def sha(path):
    with Path(path).open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()


def verify_git_sources(root,witness,*,deadline=None):
    """Verify reproducibility of the pinned controller/config objects, no checkout."""
    import subprocess,time
    selected={p:h for p,h in witness["source_pins"].items() if p.startswith(("src/boulder_v1/","configs/"))}
    mismatches=[]
    for path,digest in selected.items():
        timeout=5. if deadline is None else min(5.,deadline-time.monotonic())
        if timeout<=0:raise RuntimeError("Source verification wall bound")
        result=subprocess.run(["git","show",witness["producer_git"]+":"+path],cwd=root,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=timeout)
        if result.returncode or hashlib.sha256(result.stdout).hexdigest()!=digest:mismatches.append(path)
    return dict(objects_checked=len(selected),mismatches=mismatches,reconstructible=not mismatches,
        isolated_runtime_required=True,archive_command=["git","archive","--format=tar",witness["producer_git"],"src","configs"],
        scope="Byte source/config reproducibility only; no Native execution or old resource-account reuse")


def rotation(value):
    value=np.asarray(value,float)
    if value.shape!=(6,) or not np.isfinite(value).all():raise ValueError("Missing recorded root frame")
    matrix=np.column_stack((value[:3],value[3:],np.cross(value[:3],value[3:])))
    if not np.allclose(matrix.T@matrix,np.eye(3),atol=2e-6,rtol=0):raise ValueError("Invalid recorded root frame")
    return matrix


def replay_reference(position,velocity,action,ranges,dt,steps):
    """Nonphysical algebra matching bounded GPU reference rates, not dynamics."""
    q=np.array(position,float);v=np.array(velocity,float);acceleration=2.*dt
    def braking(distance):
        ticks=np.maximum(1.,np.ceil((np.sqrt(1.+8.*distance/(acceleration*dt))-1.)/2.))
        return (distance/dt+acceleration*ticks*(ticks-1.)/2.)/ticks
    for _ in range(steps):
        lo=np.maximum(np.maximum(-.5,v-acceleration),-braking(np.maximum(0.,q-ranges[:,0])))
        hi=np.minimum(np.minimum(.5,v+acceleration),braking(np.maximum(0.,ranges[:,1]-q)))
        if np.any(lo>hi+2e-6):raise ValueError("Recorded action/reference history is infeasible")
        v=np.clip(.5*action[:25],np.minimum(lo,hi),hi);q+=dt*v
    return q,v


def load_witness(root,spec):
    directory=Path(root)/"outputs/macro2-followup-v1"/spec["id"]
    for name,digest in spec["files"].items():
        if Path(name).name!=name or sha(directory/name)!=digest:raise ValueError("Native evidence changed: "+name)
    result=json.loads((directory/"result.json").read_text());request=json.loads((directory/"request.json").read_text())
    snapshot=json.loads((directory/"source_snapshot.json").read_text());receipt=json.loads((directory/"supervisor.json").read_text())
    if (result.get("physical_success") is not True or result.get("climb_success") is not True or result.get("problems")
            or receipt["state"]!="succeeded" or result.get("native_state_adoption") is not False
            or result["native_steps"]!=result["fatigue_updates"] or snapshot["producer_git"]!=request["producer_git"]):
        raise ValueError("Not a qualified nonlearning Native chain")
    # This historical supervisor sealed result.json only. The new catalog pins
    # ancillary model/causal files explicitly; do not invent old receipt coverage.
    if receipt["details"]["files"].get("result.json")!=spec["files"]["result.json"]:
        raise ValueError("Native receipt does not bind result")
    if any(receipt[k]!=request[k] for k in ("config","sources","producer_git","authorization_sha256")):
        raise ValueError("Native request/receipt identity mismatch")
    for name,digest in request["config"]["guide_files"].items():
        if sha(Path(request["config"]["guide"])/name)!=digest:raise ValueError("Pinned control-prior bundle changed")
    with np.load(directory/"causal_transitions.npz",allow_pickle=False) as archive:arrays={k:archive[k].copy() for k in archive.files}
    tree=ET.parse(directory/"model.xml").getroot()
    joints={j.attrib["name"]:j for j in tree.findall(".//joint") if "name" in j.attrib}
    ranges=np.array([np.fromstring(joints[m.attrib["joint"]].attrib["range"],sep=" ") for m in tree.findall("./actuator/motor")])
    if tree.find("compiler").attrib.get("angle","degree")=="degree":ranges=np.radians(ranges)
    motors=tree.findall("./actuator/motor");names=[m.attrib["joint"] for m in motors]
    limits=np.array([abs(float(m.attrib["gear"].split()[0])) for m in motors])
    with np.load(Path(request["config"]["guide"])/"dense_command_guide.npz",allow_pickle=False) as guide:
        initial_reference=guide["target_position"][0]+arrays["profile_offset"][0]
    n=len(arrays["actions"]);dt=request["config"]["dt"]
    if (n!=result["causal_transition_count"] or arrays["actions"].shape!=(n,26) or not np.isfinite(arrays["actions"]).all()
            or np.abs(arrays["actions"]).max()>1 or np.any(arrays["elapsed_s"]<=0) or np.any(arrays["elapsed_s"]>.0200000001)
            or not np.allclose(arrays["elapsed_s"]/dt,np.round(arrays["elapsed_s"]/dt),atol=1e-8,rtol=0)):
        raise ValueError("Invalid causal Native action clocks")
    for key in arrays:
        if key.startswith("obs__"):
            after="next__"+key[5:]
            if not np.array_equal(arrays[after][:-1],arrays[key][1:]):raise ValueError("Broken live observation continuity")
    if not np.allclose(arrays["preaction_time_s"][1:],arrays["preaction_time_s"][:-1]+arrays["elapsed_s"][:-1],atol=1e-9,rtol=0):
        raise ValueError("Broken Native episode clock")
    boundaries=np.flatnonzero(arrays["next_move_id"]!=arrays["move_id"])
    if len(boundaries)!=4 or not np.array_equal(arrays["move_id"][boundaries],np.arange(4)):
        raise ValueError("Require all four actual motor-history handoffs")
    contacts=list(SOURCE);positions={};options=[];maximum_reference_error=0.
    for index,(limb,target) in enumerate(ROUTE):
        selected=np.flatnonzero(arrays["move_id"]==index);first,last=int(selected[0]),int(selected[-1])
        before={k[5:]:v[first] for k,v in arrays.items() if k.startswith("obs__")}
        after={k[6:]:v[last] for k,v in arrays.items() if k.startswith("next__")}
        anchor=0 if index<3 else 1
        anchor_world=np.zeros(3) if index==0 else np.array(positions[contacts[anchor]])
        r0,r1=rotation(before["root_orientation_6d"]),rotation(after["root_orientation_6d"])
        p0=anchor_world-r0@before["contact_frames_relative"][anchor,:3]
        p1=anchor_world-r1@after["contact_frames_relative"][anchor,:3]
        for l,hold in enumerate(contacts):positions.setdefault(hold,(p0+r0@before["contact_frames_relative"][l,:3]).tolist())
        goal_world=p0+r0@before["target_relative"]
        positions[target]=goal_world.tolist()
        target_error=float(np.linalg.norm(after["end_effector_relative"][limb]-after["contact_frames_relative"][limb,:3]))
        source=contacts[limb];end=list(contacts);end[limb]=target
        events=[e for e in result["events"] if e.get("limb")==LIMBS[limb]]
        ready=next(e for e in events if e["event"]=="MOVE_READY" and e["move_index"]==index)
        separated=next(e for e in events if e["event"]=="SOURCE_SEPARATED")
        terminal=dict(measurement_valid=bool(np.all(after["measurement_valid"]==1)),limits_valid=True,
            other_supports_valid=True,friction_valid=True,history_preserved=True,both_epoch_loading_attested=True,
            source_separated=separated["applied_contact_count"]==0 and separated["endpoint_gap_m"]>.0002,
            operational_abort=False,physical_failure=False,target_hold=target,foot_attachments=0,
            acquisition_s=.1,readiness_s=.5,target_error_m=target_error,
            scope="MOVE_READY contract attests readiness; next-goal tracker is reset, not evidence of zero readiness")
        if limb>=2:
            support=next(e for e in events if e["event"]=="NATIVE_SUPPORT")
            load=next(e for e in events if e["event"]=="LOAD_COMPLETE")
            terminal.update(loading_s=load["duration_s"],applied_normal_N=support["applied_normal_force_N"],
                endpoint_normal_N=float(after["foot_state"][limb-2,0]),slip_m_s=float(after["foot_state"][limb-2,1]),
                force_epoch_scope="Applied onset plus uninterrupted both-epoch load attestation; endpoint is terminal sample")
            accepted=FootTarget(source,target).assess(terminal)
            if not accepted["qualified"]:raise ValueError("Native foot witness violates grounded contract: "+str(accepted))
        for i in selected:
            # Float32 observations are policy inputs, not exact reference state.
            # Use the actual double-precision issued history and compiled ranges.
            prior=arrays["issued_q_ref"][i-1,7:] if i else initial_reference
            rate=arrays["issued_qd_ref"][i-1,6:] if i else np.zeros(25)
            q,v=replay_reference(prior,rate,arrays["actions"][i],ranges,dt,round(arrays["elapsed_s"][i]/dt))
            maximum_reference_error=max(maximum_reference_error,float(np.max(np.abs(q-arrays["issued_q_ref"][i,7:]))),
                float(np.max(np.abs(v-arrays["issued_qd_ref"][i,6:]))))
        options.append(dict(index=index,limb=limb,target=target,source=tuple(contacts),destination=tuple(end),
            duration_s=float(arrays["elapsed_s"][selected].sum()),terminal_time_s=ready["time_s"],
            root_displacement_m=(p1-p0).tolist(),foot_or_hand_displacement_m=(p1+r1@after["end_effector_relative"][limb]-p0-r0@before["end_effector_relative"][limb]).tolist(),
            target_displacement_m=(goal_world-p0-r0@before["end_effector_relative"][limb]).tolist(),terminal=terminal,
            native_interval_work_absolute_J=sum(result["decisions"][int(i)]["info"]["measured_costs"]["work_absolute_J"] for i in selected),
            terminal_foot_normal_N=after["foot_state"][:,0].astype(float).tolist(),
            terminal_hand_equality_norm_N=after["hand_state"][:,0].astype(float).tolist(),
            row_start=first,row_end=last,terminal_before=before,terminal_after=after))
        contacts=end
    quality=result["quality"];metrics=quality["actions"]["metrics"]
    arms=np.array([any(p in name for p in ("shoulder","elbow","wrist")) for name in names])
    rms=np.array(metrics["applied_torque_Nm"]["rms"]);work=np.array(metrics["work_absolute_J"]["sum"])
    effort=dict(duration_s=quality["actions"]["duration_s"],all_motor_absolute_work_J=float(work.sum()),
        upper_absolute_work_J=float(work[arms].sum()),upper_normalized_squared_torque_integral_s=float(np.sum((rms[arms]/limits[arms])**2)*quality["actions"]["duration_s"]),
        scope="Original all-Native-interval QualityMeter, not metabolic cost or sparse-force replay")
    return dict(id=spec["id"],domain=spec["domain"],config=request["config"],profile=result["profile"],
        capabilities=tuple(float(result["profile"][k]) for k in CAPABILITIES),model_sha256=spec["files"]["model.xml"],
        producer_git=snapshot["producer_git"],source_pins=snapshot["sources"],guide_files=snapshot["guide_files"],
        hold_positions=positions,options=options,arrays=arrays,files=spec["files"],
        recorded_effort=effort,
        maximum_reference_reconstruction_error=maximum_reference_error,worker_wall_s=result.get("worker_elapsed_wall_s"),
        qualification="historical_native_chain_not_current_source_revalidation")


def conditioned_demonstrations(witness, *, option_index=0):
    """Joint-head BC data, not RL or a current-controller physical success claim."""
    a=witness["arrays"];selected=np.flatnonzero(a["move_id"]==option_index)
    values={k[5:]:v[selected] for k,v in a.items() if k.startswith("obs__") and k!="obs__clocks"}
    values["support_intent_state"]=np.zeros((len(selected),3),np.float32)  # Explicitly unavailable, not a guessed fraction.
    obs,layout=pack_target_observation(values,batched=True)
    actions=a["actions"][selected].copy();mask=np.ones_like(actions)
    if ROUTE[option_index][0]>=2:mask[:,-1]=0.  # Old foot grip labels do not label new allocation intent.
    return dict(observations=obs.astype(np.float32),actions=actions.astype(np.float32),action_label_mask=mask,
        elapsed_s=a["elapsed_s"][selected].copy(),layout=layout,
        metadata=dict(abi="boulder_target_motor_v1:legacy_partial_imitation",witness=witness["id"],option_index=option_index,
            absolute_clocks_excluded=True,controller_state_unavailable=True,full_action_labels=bool(mask.all()),
            imitation_only=True,RL_transitions=0,sparse_dynamics_restart_allowed=False))
