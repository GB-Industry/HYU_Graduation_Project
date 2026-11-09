"""New campaign's resting fixtures and independently authored static pose banks.

Old design fixtures stay untouched. Inclined treads are explicit world variants,
not friction changes or reinterpreted shoe contacts. All force estimates remain
motor feedforward only; qualification requires separately integrated evidence.
"""
from dataclasses import replace
import hashlib
import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .contact_geometry import Frame, canonical_geometry
from .geometry_preflight import inspect_pose_geometry, contact_pairs
from .mjcf_builder import build_mjcf
from .resting_layouts import layout_design, resting_scene
from .schema import ClimberProfile, Limb
from .static_state import initialize_static_reference
from .static_control import assess_static_startup
from .support_allocation import support_allocation_scope
from .whole_body_reference import solve_whole_body_reference
from .whole_body_motion import reference_frames

FIXTURES = ("symmetric", "asymmetric", "symmetric_slope15", "symmetric_slope25",
            "asymmetric_slope15", "asymmetric_slope25")


def make_fixture(fixture="symmetric", profile=None):
    if fixture not in FIXTURES:
        raise ValueError("Unknown independently versioned resting fixture")
    layout = fixture.split("_")[0]
    slope = 0. if "_slope" not in fixture else math.radians(float(fixture.split("slope")[1]))
    design, scene = layout_design(layout), resting_scene(layout)
    profile = ClimberProfile("baseline") if profile is None else profile
    c, s = math.cos(slope), math.sin(slope)
    if slope:
        regions = []
        for region in scene.contact_regions:
            if region.id.endswith("foot"):
                hx, hy, hz = region.half_size
                top = region.position[2] + hz
                region = replace(region, normal=(0., -c, -s),
                    position=(region.position[0], -(hy*c+hz*s), top-hz*c))
            regions.append(region)
        scene = replace(scene, contact_regions=tuple(regions), metadata=dict(scene.metadata, campaign_fixture=fixture))
    tree = ET.fromstring(build_mjcf(scene, profile))
    tree.find("option").attrib.update(timestep="0.002", iterations="100", tolerance="1e-10")
    xml = ET.tostring(tree, encoding="unicode")
    model = mujoco.MjModel.from_xml_string(xml)
    seed = model.qpos0.copy()
    seed[:7] = (*design["root_position"], *design["root_quaternion"])
    joints = dict(design["joints"])
    if slope:
        yaw = math.radians(design["posture_degrees"]["pelvis_yaw"])
        cy, sy = math.cos(yaw), math.sin(yaw)
        for side in ("left", "right"):
            geometry = canonical_geometry(scene.region(side+"_foot"))
            rotation = np.asarray(geometry.foot_frame.rotation)
            end = np.asarray(geometry.foot_frame.position) + rotation @ (0., .01, 0.)
            ankle = end - rotation @ (0., .09, -.025)
            hip = np.asarray(design["analytic_points"]["hips"][side])
            dy, dz = ankle[1]-hip[1], ankle[2]-hip[2]
            t, shin = .42, math.hypot(.02, .4)
            gamma = math.acos((dy*dy+dz*dz-t*t-shin*shin)/(2*t*shin))
            k = gamma + math.atan2(.02, .4)
            h = math.atan2(dy, -dz) + math.atan2(shin*math.sin(gamma), t+shin*math.cos(gamma))
            joints.update({side+"_hip_pitch":math.atan2(cy*math.sin(h),math.cos(h)),
                side+"_hip_roll":math.asin(-sy*math.sin(h)),
                side+"_hip_yaw":math.atan2(-sy*math.cos(h),cy),
                side+"_knee":k, side+"_ankle_pitch":k-h+slope})
    for name, value in joints.items():
        seed[int(model.joint(name).qposadr[0])] = value
    # Declared once, matching the historical initial-contact convention; never
    # adjusted in response to a measured load or applied as a support force.
    seed[2] -= 1e-6
    data = mujoco.MjData(model)
    metadata = dict(fixture=fixture, mjcf_xml=xml, model_xml_sha256=hashlib.sha256(xml.encode()).hexdigest(),
        scene=scene.to_dict(), profile=profile.to_dict(), design_profile=design["design_profile"],
        seed_qpos=seed.tolist(), source_compression_m=1e-6, tread_slope_deg=math.degrees(slope),
        physical_validated=False, native_steps=0, force_scope="planned reactions never applied",
        parent_design=design["id"], layout_goal_pelvis_z=design["root_position"][2])
    return model, data, scene, profile, seed, metadata


def admit_pose(model, scene, profile, qpos, *, before_optimizer=None):
    contacts = dict(scene.start_configuration)
    geometry = inspect_pose_geometry(model, qpos, contact_pairs(model, contacts))
    if not geometry.feasible:
        raise ValueError("Whole-body geometry rejected: " + geometry.reason)
    data = mujoco.MjData(model)
    reference, manager = initialize_static_reference(model, data, scene, profile, qpos, contacts)
    manager.enable_fatigue()
    plans=[];rejected=[]
    names = [model.joint(int(j)).name for j in model.actuator_trnid[:, 0]]
    upper = np.array([any(k in n for k in ("shoulder", "elbow", "wrist")) for n in names])
    for fraction in (.9,.8,.7,.6):
        if before_optimizer is not None:before_optimizer()
        with support_allocation_scope("constrained"):
            candidate = assess_static_startup(model, data, scene, profile, reference, manager, nominal_feet_fraction=fraction)
        if candidate["admissible"]:
            ff=np.array([candidate["allocation"]["torques_Nm"][n] for n in names])
            effort=(ff/model.actuator_gear[:,0])**2
            plans.append((float(np.sum(effort*upper)+.05*np.sum(effort)),fraction,candidate))
        else:rejected.append(dict(fraction=fraction,startup=candidate))
    if not plans:
        error = ValueError("All bounded support priors rejected startup")
        error.details = rejected
        raise error
    _,fraction,startup=min(plans,key=lambda p:p[0])
    ff = np.array([startup["allocation"]["torques_Nm"][n] for n in names])
    return dict(qpos=list(reference.qpos), contacts={l.value:h for l,h in contacts.items()},
        preload=[startup["feedforward_Nm"][n] for n in names], stance_feedforward=ff.tolist(),
        estimated_upper_effort=float(np.sum((ff/model.actuator_gear[:,0])**2*upper)),
        estimated_all_effort=float(np.sum((ff/model.actuator_gear[:,0])**2)),
        admission=dict(geometry_feasible=True,capture_admitted=True,startup_admissible=True,steps=0),
        physical_validated=False, role="unoptimized_ppo_start", startup=startup,
        nominal_feet_fraction=fraction, rejected_support_priors=rejected)


def author_bank(config, budget):
    from scripts.stage1_campaign import base
    model, _, scene, profile, seed, metadata = make_fixture(config["fixture"])
    bank = dict(schema="stage1_pose_bank_v1", fixture=config["fixture"],
        model_xml_sha256=metadata["model_xml_sha256"], physical_parameters=profile.to_dict(),
        controller=dict(reference_velocity_scale=0,action_scale=config["action_scale"]),
        reward=dict(id="rest_v1" if config["reward_variant"]=="rest" else "baseline",
            upper_scale=.1,all_scale=1.,pelvis_goal_z=metadata["layout_goal_pelvis_z"],reach_s=4.),
        starts=[], candidates=[], rejected=[], fixture_metadata=metadata,
        source="Independent static geometry and actual instantaneous admission, no trajectory or action labels")
    if config["variant"]>=1:
        bank["controller"].update(feedforward_mode="measured",allocation_period_intervals=50,nominal_feet_fraction=.8)
    root, frames = reference_frames(model, seed)
    waist = {n:float(seed[int(model.joint(n).qposadr[0])]) for n in ("waist_yaw","waist_pitch","waist_roll")}
    # Higher valid starts must actively lower the body; held-out postures are
    # declared separately before any physical or policy evaluation.
    proposals = [("nominal","train",0.,0.,0.),("raised02","train",.02,0.,0.),
        ("raised04","train",.04,0.,0.),("raised06","train",.06,.005,0.),
        ("heldout03","heldout",.03,-.005,0.),("heldout05","heldout",.05,.003,.025)]
    for identity, split, dz, dy, yaw in proposals:
        budget.check()
        if budget.job["runtime_cap_s"]-(base.clock()-budget._started_clock)<90.:
            break
        try:
            dz *= 1. + .25*max(0,config["variant"]-1)
            if identity=="nominal":qpos=seed.copy()
            else:
                budget.charge("optimizer_updates")
                c,s=math.cos(yaw),math.sin(yaw)
                rotation=np.array(((c,-s,0.),(s,c,0.),(0.,0.,1.)))@root.rotation
                position=np.asarray(root.position)+[0.,dy,dz]
                solved=solve_whole_body_reference(model,scene,profile,seed,dict(scene.start_configuration),
                    root_target=Frame(tuple(position),tuple(map(tuple,rotation))),
                    waist_target=waist|dict(waist_yaw=waist["waist_yaw"]-yaw),support_frames=frames,
                    max_iterations=64,tolerance=1e-6)
                if not solved.converged:raise ValueError(solved.reason)
                qpos=np.array(solved.qpos)
            entry=admit_pose(model,scene,profile,qpos,before_optimizer=lambda:budget.charge("optimizer_updates"))
            bank["starts"].append(entry|dict(id=config["fixture"]+"_"+identity,split=split,family=identity))
        except ValueError as error:
            bank["rejected"].append(dict(id=identity,error=str(error),details=getattr(error,"details",None)))
    if bank["starts"]:
        nominal=bank["starts"][0]
        bank["reward"].update(upper_scale=max(.01,nominal["estimated_upper_effort"]),all_scale=max(.1,nominal["estimated_all_effort"]))
    return bank
