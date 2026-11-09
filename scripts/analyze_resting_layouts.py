#!/usr/bin/env python3
"""Pure arithmetic/evidence analysis and SVG projections, never physics or GL.

The new worlds and poses are geometry proposals. The original historical data is
read and hash-verified, never re-simulated or modified. No numerical optimizer,
MuJoCo runtime, force solve, actor or GPU library is imported.
"""
import argparse
import csv
import hashlib
from html import escape
import importlib
import json
import math
from pathlib import Path
import sys
from types import ModuleType
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
# The public package initializer eagerly imports physical owners. A private
# geometry namespace loads only the same pure source modules, not that initializer.
_geometry = ModuleType("_resting_geometry")
_geometry.__path__ = [str(ROOT / "src/boulder_v1")]
sys.modules[_geometry.__name__] = _geometry
_layouts = importlib.import_module("_resting_geometry.resting_layouts")
layout_design, resting_scene = _layouts.layout_design, _layouts.resting_scene
build_mjcf = importlib.import_module("_resting_geometry.mjcf_builder").build_mjcf
ClimberProfile = importlib.import_module("_resting_geometry.schema").ClimberProfile

STAGE = ROOT / "outputs/macro2-stance-stage1-v1"
PROPOSAL = ROOT / "configs/macro2_resting_qualification_proposal_v1.json"
SOURCE_BANK_JOB = "7dddca9e00a24b00b8a7ed4f28146ae7"
EVALUATION_JOB = "3a69474dde0843c3b185b03f0fef699b"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def historical_pins(proposal):
    preservation = proposal["historical_preservation"]
    inventory = preservation["inventory_reference"]
    if sha(inventory["path"]) != inventory["sha256"]:
        raise ValueError("Historical inventory changed")
    pins = json.loads(Path(inventory["path"]).read_text())["old_account_sha256"].copy()
    for row in preservation["additional_pins"]:
        if row["path"] in pins and pins[row["path"]] != row["sha256"]:
            raise ValueError("Conflicting historical pin")
        pins[row["path"]] = row["sha256"]
    for name, digest in pins.items():
        path = Path(name)
        if path != path.resolve() or sha(path) != digest:
            raise ValueError("Historical bytes changed: " + name)
        if path.suffix == ".sqlite3" and any(Path(name + s).exists() for s in ("-wal", "-journal", "-shm")):
            raise ValueError("Historical account has SQLite sidecar")
    if len(pins) != preservation["expanded_pin_count"]:
        raise ValueError("Historical pin count mismatch")
    return pins


def sealed_json(job_id, name):
    # Only immutable, closed SQLite access; no application supervisor status/get.
    import sqlite3
    with sqlite3.connect((STAGE / "ledger.sqlite3").as_uri() + "?mode=ro&immutable=1", uri=True) as db:
        row = db.execute("SELECT payload FROM jobs WHERE id=?", (job_id,)).fetchone()
    job = json.loads(row[0])
    path = STAGE / job_id / name
    if job["state"] != "succeeded" or job["output"] != str(path.parent) or sha(path) != job["details"]["files"].get(name):
        raise ValueError("Sealed historical producer mismatch")
    return json.loads(path.read_text()) if path.suffix == ".json" else path.read_text()


def historical_design(bank, xml):
    """Exact sagittal FK of the saved C0 reference, not an integrated new pose."""
    start = next(s for s in bank["starts"] if s["id"] == "C0_start_0")
    root = start["qpos"][:3]
    if start["qpos"][3:7] != [1., 0., 0., 0.]:
        raise ValueError("Historical analytic reference expects its recorded identity root")
    joints = dict(zip(bank["authoring"]["torque_order"], start["qpos"][7:]))
    profile = bank["physical_parameters"]
    for name, value in joints.items():
        if any(word in name for word in ("roll", "yaw")) and abs(value) > 1e-10:
            raise ValueError("Historical reference is not the declared sagittal seed")
    scale = profile["torso_length"] / .55
    a, b = .142 * scale, .2725 * scale
    waist = joints["waist_pitch"]
    points = {"pelvis": root.copy(), **{k: {} for k in ("shoulders", "elbows", "wrists", "hands", "hips",
        "knees", "ankles", "foot_sites", "shoe_centers", "sole_corners")}}
    for side, sign in (("left", -1), ("right", 1)):
        p, e = joints[side + "_shoulder_pitch"], joints[side + "_elbow"]
        shoulder = [root[0] + sign * profile["shoulder_width"] / 2, root[1] - b * math.sin(waist), root[2] + a + b * math.cos(waist)]
        elbow = [shoulder[0], shoulder[1] + profile["upper_arm_length"] * math.sin(waist+p), shoulder[2] - profile["upper_arm_length"] * math.cos(waist+p)]
        wrist = [elbow[0], elbow[1] + profile["forearm_length"] * math.sin(waist+p+e), elbow[2] - profile["forearm_length"] * math.cos(waist+p+e)]
        hand_angle = waist + p + e + joints[side + "_wrist"]
        if abs(hand_angle - math.pi/2) > 1e-10:
            raise ValueError("Historical palm normal changed")
        hand = [wrist[0], wrist[1] + .04, wrist[2]]
        h, k, ankle_pitch = (joints[side + "_" + n] for n in ("hip_pitch", "knee", "ankle_pitch"))
        if abs(h-k+ankle_pitch) > 1e-10:
            raise ValueError("Historical shoe is not the declared flat reference")
        hip = [root[0] + sign * .85 * profile["hip_width"]/2, root[1], root[2] - .049*scale]
        knee = [hip[0], hip[1] + profile["thigh_length"]*math.sin(h), hip[2] - profile["thigh_length"]*math.cos(h)]
        ankle = [knee[0], knee[1] + .02*math.cos(h-k) + profile["shin_length"]*math.sin(h-k),
                 knee[2] + .02*math.sin(h-k) - profile["shin_length"]*math.cos(h-k)]
        foot, shoe = [ankle[0], ankle[1]+.09, ankle[2]-.025], [ankle[0], ankle[1]+.035, ankle[2]-.018]
        corners = [[shoe[0]+x*.04, shoe[1]+y*.095, shoe[2]-.018] for x,y in ((-1,-1),(1,-1),(1,1),(-1,1))]
        for name, value in (("shoulders", shoulder), ("elbows", elbow), ("wrists", wrist), ("hands", hand),
                ("hips", hip), ("knees", knee), ("ankles", ankle), ("foot_sites", foot), ("shoe_centers", shoe), ("sole_corners", corners)):
            points[name][side] = value
    tree = ET.fromstring(xml)
    holds = []
    for body in tree.findall("./worldbody/body"):
        geom = body.find("geom")
        if geom is None or not geom.get("name", "").startswith("geom_"):
            continue
        name = geom.get("name")[5:]
        holds.append(dict(id=name, center=list(map(float, body.get("pos").split())), shape=geom.get("type"), size=list(map(float, geom.get("size").split()))))
    return dict(id="historical_high_reach_C0", layout="historical", design_profile=profile, root_position=root,
        root_quaternion=start["qpos"][3:7], joints=joints, analytic_points=points, holds=holds,
        posture_degrees=dict(joints={k:math.degrees(v) for k,v in joints.items()},pelvis_yaw=0.),
        source="Sealed C0 static reference; prior physical witness exists, no new integration", physical_validated=False)


def reach_diagnosis(original, failures):
    profile, root = original["design_profile"], original["root_position"]
    upper, fore = profile["upper_arm_length"], profile["forearm_length"]
    arm, outer = upper+fore, upper+fore+.04
    scale = profile["torso_length"]/.55
    a, b = .142*scale, .2725*scale
    hands = {h["id"][:-5]: [h["center"][0], h["center"][1]-.026, h["center"][2]]
        for h in original["holds"] if h["id"] in ("left_hand", "right_hand")}
    def rotated(v, yaw):
        c,s=math.cos(yaw),math.sin(yaw)
        return [c*v[0]-s*v[1],s*v[0]+c*v[1],v[2]]
    def assess(parameters):
        dx,dy,dz,root_yaw,waist_yaw,pitch=parameters
        result={}
        for side,sign in (("left",-1),("right",1)):
            w=original["joints"]["waist_pitch"]+pitch
            shoulder=rotated([sign*profile["shoulder_width"]/2,-b*math.sin(w),b*math.cos(w)],waist_yaw)
            shoulder[2]+=a;shoulder=rotated(shoulder,root_yaw)
            shoulder=[shoulder[i]+root[i]+(dx,dy,dz)[i] for i in range(3)]
            hand=hands[side];wrist=[hand[0],hand[1]-.04,hand[2]]
            result[side]=dict(shoulder=shoulder,hand_site_distance_m=math.dist(hand,shoulder),
                wrist_distance_m=math.dist(wrist,shoulder),outer_bound_m=outer,exact_normal_wrist_bound_m=arm,
                violates_outer_bound=math.dist(hand,shoulder)>outer,
                violates_exact_normal_bound=math.dist(wrist,shoulder)>arm)
        return result
    nominal=assess([0.]*6)
    shoulder=nominal["left"]["shoulder"]
    wrist=[hands["left"][0],hands["left"][1]-.04,hands["left"][2]]
    horizontal_squared=(wrist[0]-shoulder[0])**2+(wrist[1]-shoulder[1])**2
    floor=hands["left"][2]-(a+b*math.cos(original["joints"]["waist_pitch"]))-math.sqrt(arm**2-horizontal_squared)
    mean_hand_z=sum(h[2] for h in hands.values())/2
    failed={r["id"]:assess(r["parameters"]) for r in failures if r["id"] in ("C0_start_1","C0_start_2","C0_start_3") and r["stage"]=="start"}
    return dict(arm_wrist_max_m=arm,arm_site_outer_max_m=outer,leg_segment_sum_m=profile["thigh_length"]+profile["shin_length"],
        shoulder_center_vertical_outer_m=a+b,nominal=nominal,fixed_root_xy_waist_exact_normal_pelvis_floor_m=floor,
        available_fixed_root_xy_lowering_m=root[2]-floor,
        any_orientation_paired_hand_pelvis_outer_floor_m=mean_hand_z-(a+b)-outer,
        exact_normal_paired_hand_pelvis_floor_m=mean_hand_z-(a+b)-arm,
        scope="Necessary reach bounds, not a search, equilibrium or collision certificate; paired outer floor allows even arbitrary palm orientation",
        failed_prescribed_crouches=failed)


def geometry_measures(design):
    holds={h["id"]:h for h in design["holds"]}
    values={}
    for side in ("left","right"):
        hand,foot=holds[side+"_hand"],holds[side+"_foot"]
        top=foot["center"][2]+foot["size"][2]
        values[side]=dict(hand_foot_center_vertical_separation_m=hand["center"][2]-foot["center"][2],
            hand_anchor_to_foot_top_vertical_separation_m=hand["center"][2]-top,
            pelvis_above_foot_top_m=design["root_position"][2]-top,
            hand_center_wall_standoff_m=-hand["center"][1],foot_center_wall_standoff_m=-foot["center"][1],
            foot_back_face_wall_gap_m=-(foot["center"][1]+foot["size"][1]))
    return values


def comparison_svg(designs, view):
    """Deterministic orthographic geometry, with no graphics or physics backend."""
    if view not in ("front","side"):
        raise ValueError("Require front or side")
    scale=280.;width=1500;height=780
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#f5f3ee"/>',
        f'<text x="30" y="32" font-family="monospace" font-size="20" fill="#172b34">RESTING BENCHMARK / {view.upper()} / SAME METRE SCALE</text>',
        '<text x="30" y="57" font-family="monospace" font-size="13">OFFLINE KINEMATIC PROJECTIONS, NOT PHYSICAL VALIDATION. No force or contact patch is inferred.</text>']
    for col,d in enumerate(designs):
        x0=col*500
        def project(v):
            return x0+250+scale*v[0] if view=="front" else x0+410+scale*v[1], 690-scale*v[2]
        def line(a,b,color,width=3,dash=""):
            x,y=project(a);u,v=project(b)
            parts.append(f'<line x1="{x:.3f}" y1="{y:.3f}" x2="{u:.3f}" y2="{v:.3f}" stroke="{color}" stroke-width="{width}" {dash}/>')
        def label(v,text,color="#172b34",offset=8):
            x,y=project(v);parts.append(f'<text x="{x+offset:.3f}" y="{y-5:.3f}" font-family="monospace" font-size="11" fill="{color}">{escape(text)}</text>')
        parts.append(f'<text x="{x0+25}" y="95" font-family="monospace" font-size="17">{escape(d["id"])}</text>')
        for z in [i*.2 for i in range(11)]:
            line([-.78 if view=="front" else 0.,-.84,z],[.78 if view=="front" else 0.,.15,z],"#d8dcd8",1)
            parts.append(f'<text x="{x0+6}" y="{690-scale*z:.3f}" font-family="monospace" font-size="10">{z:.1f}m</text>')
        if view=="side":
            line([0,0,0],[0,0,2.05],"#7f8a8d",6);label([0,0,2.04],"wall y=0",offset=-86)
        p=d["analytic_points"]
        supports={"left_hand","right_hand","left_foot","right_foot"}
        for h in d["holds"]:
            if h["id"] not in supports:
                continue
            x,y=project(h["center"])
            if h["shape"]=="sphere":
                parts.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="{h["size"][0]*scale:.3f}" fill="#213d4b"/>')
            else:
                half=h["size"][0 if view=="front" else 1]*scale;hz=h["size"][2]*scale
                parts.append(f'<rect x="{x-half:.3f}" y="{y-hz:.3f}" width="{2*half:.3f}" height="{2*hz:.3f}" fill="#547267"/>')
        for side,color in (("left","#157a9a"),("right","#c16c30")):
            for a,b in (("hips","knees"),("knees","ankles"),("shoulders","elbows"),("elbows","wrists"),("wrists","hands")):
                line(p[a][side],p[b][side],color,8)
            line(p["pelvis"],p["shoulders"][side],"#64757b",12)
            line(p["pelvis"],p["hips"][side],"#64757b",9)
            for group in ("elbows","knees","hips"):
                x,y=project(p[group][side]);parts.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="5" fill="{color}" stroke="#f5f3ee"/>')
            center=p["shoe_centers"][side];x,y=project(center);half=(.04 if view=="front" else .095)*scale
            parts.append(f'<rect x="{x-half:.3f}" y="{y-.018*scale:.3f}" width="{2*half:.3f}" height="{.036*scale:.3f}" fill="{color}"/>')
            if view=="front" or side=="left":
                offset=-94 if side=="left" and view=="front" else 10
                label(p["elbows"][side],f'E {d["posture_degrees"]["joints"][side+"_elbow"]:.1f} deg',color,offset)
                label(p["knees"][side],f'K {d["posture_degrees"]["joints"][side+"_knee"]:.1f} deg',color,offset)
        x,y=project(p["pelvis"]);parts.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="8" fill="#9b476d"/>')
        label(p["pelvis"],f'pelvis z={p["pelvis"][2]:.3f}m',offset=15)
        for i,text in enumerate((f'Pelvis yaw {d["posture_degrees"]["pelvis_yaw"]:.1f} deg; shoes flat',
                "Historic reference; old physical evidence" if col==0 else "NEW GEOMETRY ONLY / FORCES UNMEASURED",
                "Left blue / right ochre; E=elbow, K=knee")):
            parts.append(f'<text x="{x0+25}" y="{727+i*19}" font-family="monospace" font-size="11">{escape(text)}</text>')
    parts.append('</svg>');return "\n".join(parts)


def foot_svg(designs):
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1500" height="440"><rect width="100%" height="100%" fill="#f5f3ee"/>',
        '<text x="25" y="30" font-family="monospace" font-size="19">SOLE / TREAD TOP PROJECTION: OVERLAP IS NOT A MEASURED PRESSURE PATCH</text>']
    for col,d in enumerate(designs):
        x0=500*col
        parts.append(f'<text x="{x0+25}" y="65" font-family="monospace" font-size="15">{escape(d["id"])}</text>')
        def xy(x,y):return x0+250+600*x,100-430*y
        for side in ("left","right"):
            h=next(h for h in d["holds"] if h["id"]==side+"_foot")
            cx,cy,_=h["center"];hx,hy,_=h["size"]
            x,y=xy(cx-hx,cy+hy)
            parts.append(f'<rect x="{x:.3f}" y="{y:.3f}" width="{1200*hx:.3f}" height="{860*hy:.3f}" fill="#c0cfc0" stroke="#547267"/>')
            cx,cy,_=d["analytic_points"]["shoe_centers"][side]
            x,y=xy(cx-.04,cy+.095)
            parts.append(f'<rect x="{x:.3f}" y="{y:.3f}" width="48" height="81.7" fill="none" stroke="#213d4b" stroke-width="2"/>')
            medial_x=cx+.024 if side=="left" else cx-.04
            x,y=xy(medial_x,cy+.095)
            parts.append(f'<rect x="{x:.3f}" y="{y:.3f}" width="9.6" height="81.7" fill="#cba35b" opacity=".65"/>')
            x,y=xy(cx,cy-.12);parts.append(f'<text x="{x-16:.3f}" y="{y:.3f}" font-family="monospace" font-size="11">{side}</text>')
        x,y=xy(-.34,0);u,v=xy(.34,0);parts.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="#7f8a8d" stroke-width="4"/>')
        parts.append(f'<text x="{x0+25}" y="385" font-family="monospace" font-size="11">Gold: anatomical medial outer-20% band, NOT load.</text>')
        parts.append(f'<text x="{x0+25}" y="407" font-family="monospace" font-size="11">Shoe yaw=0 here; no loaded-edge claim. Wall at y=0.</text>')
    parts.append('</svg>');return "\n".join(parts)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True);parser.add_argument("--figures",type=Path,required=True)
    args=parser.parse_args(argv);output=args.output.absolute();figures=args.figures.absolute()
    if any(p.exists() or p!=p.resolve() or not p.parent.is_dir() for p in (output,figures)):
        parser.error("Require two new canonical directories in existing parents")
    if output.parent!=ROOT/"outputs" or figures.parent!=ROOT/"docs/verification":
        parser.error("Keep analysis under outputs and figures under docs/verification")
    proposal=json.loads(PROPOSAL.read_text());pins=historical_pins(proposal)
    if proposal["authorization"] or proposal["dispatch_authorized"] or proposal["approval"]["approved"]:
        raise ValueError("This is an unapproved planning-only analysis")
    for name,digest in proposal["input_sha256"].items():
        if sha(ROOT/name)!=digest:raise ValueError("Proposed design source hash changed")
    bank=sealed_json(SOURCE_BANK_JOB,"validated-bank.json")
    xml=sealed_json(SOURCE_BANK_JOB,"model.xml")
    evaluation=sealed_json(EVALUATION_JOB,"evaluation.json")
    original=historical_design(bank,xml);new=[layout_design(k) for k in ("symmetric","asymmetric")]
    for d in [original,*new]:
        d["geometry_measures"]=geometry_measures(d)
    diagnosis=reach_diagnosis(original,bank["authoring"]["failed_proposals"])
    measurements=[]
    names=bank["authoring"]["torque_order"]
    for arm in ("zero","ppo"):
        for m in evaluation["arms"][arm]:
            if m["start_id"] not in ("C0_start_0","C0_start_7","LF_foot_target_start_11"):
                continue
            duration=m["duration_s"];integrals=m["motor_torque_squared_integral_Nm2_s"]
            rms=[math.sqrt(v/duration) for v in integrals]
            upper=[i for i,n in enumerate(names) if any(w in n for w in ("shoulder","elbow","wrist"))]
            legs=[i for i,n in enumerate(names) if any(w in n for w in ("hip","knee","ankle"))]
            force=m["mean_external_support_applied_N"]
            measurements.append(dict(layout="historical",pose=m["start_id"],controller=arm,scope="six_second_actual_GPU_hold",
                upper_effort=m["upper_motor_normalized_torque_squared_time_mean"],all_effort=m["all_motor_normalized_torque_squared_time_mean"],
                upper_aggregate_RMS_Nm=math.sqrt(sum(rms[i]**2 for i in upper)),leg_aggregate_RMS_Nm=math.sqrt(sum(rms[i]**2 for i in legs)),
                per_joint_RMS_Nm=dict(zip(names,rms)),feet_vertical_N=sum(f[2] for f in force[:2]),hands_vertical_N=sum(f[2] for f in force[2:]),
                work_J=m["work_J"],valid_contact_s=m["valid_contact_s"],stable_s=m["stable_s"],duration_s=duration))
    for d in new:
        measurements.append(dict(layout=d["id"],pose="analytic_reference",controller=None,scope="UNMEASURED_NOT_PHYSICALLY_VALIDATED",
            upper_effort=None,all_effort=None,upper_aggregate_RMS_Nm=None,leg_aggregate_RMS_Nm=None,
            per_joint_RMS_Nm=None,feet_vertical_N=None,hands_vertical_N=None,work_J=None,valid_contact_s=None,stable_s=None,duration_s=None))
    report=dict(schema="resting_layout_analysis_v1",source_commit="2c1641a",historical_pins=pins,
        historical_reference=original,diagnosis=diagnosis,new_layouts=new,measurements=measurements,
        native_steps=0,force_solves=0,optimizer_calls=0,gpu_execution=False,gl_rendering=False,
        new_physical_evidence_available=False,inside_edge="Not inferred from yaw or footprint overlap; no shoe fix justified",
        next_action="Explicit approval and new verified supervisor for the separate qualification proposal; no PPO authorized",
        analysis_source_sha256=sha(Path(__file__).resolve()),proposal_sha256=sha(PROPOSAL),
        layout_source_sha256=sha(ROOT/"src/boulder_v1/resting_layouts.py"))
    output.mkdir();figures.mkdir()
    for d in new:
        tree=ET.fromstring(build_mjcf(resting_scene(d["layout"]),ClimberProfile("baseline")))
        tree.find("option").attrib.update(timestep="0.002",iterations="100",tolerance="1e-10")
        data=ET.tostring(tree,encoding="unicode")
        (output/(d["id"]+".xml")).write_text(data,encoding="ascii")
        d["model_xml_sha256"]=hashlib.sha256(data.encode()).hexdigest()
    for name,data in (("front.svg",comparison_svg([original,*new],"front")),("side.svg",comparison_svg([original,*new],"side")),("feet.svg",foot_svg([original,*new]))):
        ET.fromstring(data)
        (figures/name).write_text(data,encoding="ascii")
    report["figure_sha256"]={str((figures/name).relative_to(ROOT)):sha(figures/name) for name in ("front.svg","side.svg","feet.svg")}
    (output/"report.json").write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="ascii")
    with (output/"comparisons.csv").open("x",newline="") as stream:
        keys=tuple(k for k in measurements[0] if k!="per_joint_RMS_Nm")
        writer=csv.DictWriter(stream,fieldnames=keys,extrasaction="ignore");writer.writeheader();writer.writerows(measurements)
    historical_pins(proposal)
    print(json.dumps(dict(output=str(output),figures=str(figures),old_pins_verified=len(pins),
        native_steps=0,force_solves=0,optimizer_calls=0,new_layouts_physically_validated=False,
        report_sha256=sha(output/"report.json")),indent=2))
    return 0


if __name__=="__main__":raise SystemExit(main())
