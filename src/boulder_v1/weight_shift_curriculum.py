"""Pure Stage2 layout/split/metric contracts, not a campaign or physics owner.

The supervised caller must verify authority and sealed producer receipts. These
functions never construct an engine, optimize a pose, or qualify physics from IK.
"""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import random

CONTRACT = Path(__file__).resolve().parents[2] / "configs/macro2_stage2_multilayout_contract_v1.json"
LIMBS = ("LEFT_HAND", "RIGHT_HAND", "LEFT_FOOT", "RIGHT_FOOT")
FEET = ("LEFT_FOOT", "RIGHT_FOOT")
GEOMETRIC_CHECKS = ("reach", "compiled_ROM", "whole_shoe_clearance", "capture_geometry")


def contract():
    return json.loads(CONTRACT.read_text())


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def geometry_id(scene):
    """Physical geometry identity excludes labels, posture, profile and metadata."""
    regions = {r["id"]: r for r in scene["contact_regions"]}
    def physical(row):
        values={k: row[k] for k in ("source_type", "position", "normal", "affordances", "radius", "half_size") if k in row}
        if "affordances" in values:values["affordances"]=sorted(values["affordances"])
        return values
    supports = {limb: physical(regions[scene["start_configuration"][limb]]) for limb in LIMBS}
    selected = set(scene["start_configuration"].values())
    extra = [physical(r) for r in scene["contact_regions"] if r["id"] not in selected]
    walls = [{k: w[k] for k in ("center", "size", "normal")} for w in scene["walls"]]
    def canonical(value):
        if type(value) in (int, float):
            if not math.isfinite(value): raise ValueError("Nonfinite geometry")
            return round(float(value), 12) or 0.
        if isinstance(value, dict): return {k: canonical(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)): return [canonical(v) for v in value]
        return value
    physical_scene = canonical(dict(scale=scene["scale"], supports=supports, extra=extra, walls=walls))
    # Ordering of unrelated environment declarations must not create a fake holdout.
    physical_scene["extra"].sort(key=lambda x: json.dumps(x, sort_keys=True))
    physical_scene["walls"].sort(key=lambda x: json.dumps(x, sort_keys=True))
    return hashlib.sha256(json.dumps(physical_scene, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _layout_scene(base_scene, parameters):
    scene = deepcopy(base_scene)
    supports = {limb: next(r for r in scene["contact_regions"] if r["id"] == scene["start_configuration"][limb]) for limb in LIMBS}
    hand_mid = sum(supports[l]["position"][0] for l in LIMBS[:2]) / 2
    foot_mid = sum(supports[l]["position"][0] for l in LIMBS[2:]) / 2
    for limb, row in supports.items():
        sign = 1. if limb.startswith("LEFT") else -1.
        position = list(row["position"])
        mid, scale = (hand_mid, parameters[0]) if limb.endswith("HAND") else (foot_mid, parameters[1])
        position[0] = mid + scale * (position[0] - mid)
        position[2] += parameters[2] + sign * parameters[4] / 2 if limb.endswith("HAND") else sign * parameters[3] / 2
        row["position"] = position
    return scene


def layout_candidate(base_scene, region_id, *, seed=None):
    """Author only bounded geometry. All output layouts still require real physics."""
    rules = contract()
    if geometry_id(base_scene) != rules["foundation"]["geometry_id"]:
        raise ValueError("Start from the exact qualified symmetric15 resting geometry")
    region = next((r for r in rules["candidate_regions"] if r["id"] == region_id), None)
    if region is None: raise ValueError("Unknown declared layout region")
    values = list(region["center"])
    if seed is not None:
        if type(seed) is not int: raise ValueError("Explicit integer randomization seed required")
        rng = random.Random(seed)
        values = [v + rng.uniform(-h, h) for v, h in zip(values, rules["randomization_half_width"])]
    scene = _layout_scene(base_scene, values)
    return dict(schema="weight_shift_layout_candidate_v1", region_id=region_id, partition=region["partition"],
        parameters=values, randomization_seed=seed, scene=scene, geometry_id=geometry_id(scene),
        parent_geometry_id=geometry_id(_layout_scene(base_scene, region["center"])), geometry_only=True, physical_qualified=False,
        model_sha256=None,profile_sha256=None,
        geometric_checks={k: False for k in GEOMETRIC_CHECKS},
        scope="Bounded proposal only: no reach/ROM/shoe/capture solve, integrated hold or unloading has been performed")


def assert_layout_split(candidates):
    candidates = tuple(candidates)
    rules = contract()
    owners = {}
    regions = {r["id"]: r for r in rules["candidate_regions"]}
    for item in candidates:
        region = regions.get(item["region_id"])
        if region is None or item["partition"] != region["partition"]: raise ValueError("Unknown or relabeled layout region")
        values = item["parameters"]
        if len(values) != len(region["center"]) or any(not _finite(v) or abs(v-c)>h+1e-12
                for v,c,h in zip(values,region["center"],rules["randomization_half_width"])):
            raise ValueError("Geometry proposal lies outside its declared region")
        identity = geometry_id(item["scene"])
        if identity != item["geometry_id"]: raise ValueError("Geometry changed after layout identity was frozen")
        if identity in owners and owners[identity] != item["partition"]:
            raise ValueError("Seen geometry leaked across layout partitions; new posture is not a new layout")
        owners[identity] = item["partition"]
    for item in candidates:
        region = regions[item["region_id"]]
        seed = item["randomization_seed"]
        if seed is not None and type(seed) is not int: raise ValueError("Explicit integer randomization seed required")
        rng = random.Random(seed) if seed is not None else None
        expected = [c + rng.uniform(-h, h) if rng else c for c, h in zip(region["center"], rules["randomization_half_width"])]
        if any(abs(v - e) > 1e-12 for v, e in zip(item["parameters"], expected)):
            raise ValueError("Layout parameters do not match their declared seed")
        p = item["parameters"]
        base = _layout_scene(item["scene"], [1 / p[0], 1 / p[1], -p[2], -p[3], -p[4]])
        if geometry_id(base) != rules["foundation"]["geometry_id"]:
            raise ValueError("Layout geometry does not match its declared parameter region")
        if item["parent_geometry_id"] != geometry_id(_layout_scene(base, region["center"])):
            raise ValueError("Randomized layout is not bound to its declared parent geometry")
    for a in rules["candidate_regions"]:
        for b in rules["candidate_regions"]:
            if a["partition"] == b["partition"]: continue
            widths = rules["randomization_half_width"]
            if all(abs(x-y)<=2*h for x,y,h in zip(a["center"],b["center"],widths)):
                raise ValueError("Training and held-out geometry regions overlap")


def physical_trial_errors(trial):
    """Validate measured full-window mechanics, never predicted forces or intent."""
    gate = contract()["qualification"]
    errors = []
    for key in ("duration_s", "expected_duration_s", "valid_support_fraction", "stable_fraction", "final_ready_s",
                "slip_max_m_s", "stance_normal_min_N", "native_dt_s", "normal_alignment_min", "friction_utilization_max",
                "root_linear_speed_max_m_s", "root_angular_speed_max_rad_s", "hinge_speed_max_rad_s",
                "reference_speed_max_rad_s", "reference_acceleration_max_rad_s2"):
        if not _finite(trial.get(key)): errors.append("missing/nonfinite " + key)
    if errors: return errors
    if trial.get("complete") is not True or trial["expected_duration_s"] < gate["minimum_scored_duration_s"] or trial["duration_s"]+1e-6 < trial["expected_duration_s"]:
        errors.append("incomplete physical horizon")
    if type(trial.get("integrated_intervals")) is not int or trial["integrated_intervals"] <= 0:
        errors.append("no actual integration")
    elif not .001<=trial["native_dt_s"]<=.002 or trial["integrated_intervals"]*trial["native_dt_s"]+1e-6<trial["duration_s"]:
        errors.append("integration clock/interval coverage mismatch")
    if trial.get("both_epochs_measured") is not True: errors.append("missing applied/endpoint evidence")
    if trial["valid_support_fraction"] < .999 or trial["stable_fraction"] < .9 or not .5 <= trial["final_ready_s"] <= trial["duration_s"]:
        errors.append("support/stability/readiness failed")
    if not 0<=trial["valid_support_fraction"]<=1 or not 0<=trial["stable_fraction"]<=1:
        errors.append("invalid coverage fractions")
    if not 0<=trial["slip_max_m_s"]<=.01 or trial["stance_normal_min_N"] <= 5.:
        errors.append("physical support/slip gate failed")
    if (not .9 <= trial["normal_alignment_min"] <= 1. + 1e-9 or not 0<=trial["friction_utilization_max"]<=1.
            or not 0<=trial["root_linear_speed_max_m_s"]<=.1 or not 0<=trial["root_angular_speed_max_rad_s"]<=.5
            or not 0<=trial["hinge_speed_max_rad_s"]<=1. or not 0<=trial["reference_speed_max_rad_s"]<=.5
            or not 0<=trial["reference_acceleration_max_rad_s2"]<=2.):
        errors.append("original alignment/friction/motion/reference gates failed")
    if (any(type(trial.get(k)) is not int or trial[k] != 0 for k in ("physical_failures", "operational_aborts", "ROM_violations", "torque_violations",
            "hand_capacity_violations", "unintended_contacts", "foot_equalities"))
            or not _finite(trial.get("root_force_max_abs_N")) or trial["root_force_max_abs_N"] != 0):
        errors.append("physical limits, measurement coverage, or support shortcuts failed")
    if trial.get("task") == "unload":
        window = trial.get("unload_window", {})
        if not isinstance(window, dict): return errors + ["missing actual unload-window measurement"]
        fields = ("duration_s", "gap_min_m", "normal_force_max_N", "resultant_force_max_N", "other_three_valid_fraction", "ready_s")
        if any(not _finite(window.get(k)) for k in fields): errors.append("missing actual unload-window measurement")
        elif (not .5 <= window["duration_s"] <= trial["duration_s"] or window["gap_min_m"] <= .0002
                or not 0 <= window["normal_force_max_N"] <= 1. or not 0 <= window["resultant_force_max_N"] <= 1.
                or not .999 <= window["other_three_valid_fraction"] <= 1. or not .5 <= window["ready_s"] <= window["duration_s"]):
            errors.append("real sustained three-support unloading failed")
        if (type(window.get("assembled_contacts_max")) is not int or window["assembled_contacts_max"] != 0 or window.get("both_epochs_measured") is not True
                or trial.get("readiness_contract") != "weight_shift_three_support_v1" or trial.get("target_foot") not in FEET):
            errors.append("unload contact absence/identity/readiness contract failed")
    elif trial.get("task") != "four_point_hold": errors.append("unknown physical task")
    return errors


def qualification_errors(layout, trials, *, verified_receipts, required_backends):
    """Caller-provided receipt IDs must have been authenticated by its supervisor."""
    required_backends = tuple(required_backends)
    if not required_backends: raise ValueError("Operative campaign must freeze required backend coverage")
    assert_layout_split([layout])
    errors = ["unperformed geometry check: " + k for k in GEOMETRIC_CHECKS if layout["geometric_checks"].get(k) is not True]
    for key in ("model_sha256","profile_sha256"):
        value=layout.get(key)
        if not isinstance(value,str) or len(value)!=64 or any(c not in "0123456789abcdef" for c in value):errors.append("unbound "+key)
    valid = set()
    for trial in trials:
        if trial.get("geometry_id") != layout["geometry_id"] or trial.get("receipt_id") not in verified_receipts:
            continue
        if any(layout.get(k) is None or trial.get(k)!=layout[k] for k in ("model_sha256","profile_sha256")):continue
        if physical_trial_errors(trial): continue
        valid.add((trial.get("backend"), trial["task"], trial.get("target_foot")))
    for backend in required_backends:
        for task, foot in (("four_point_hold", None), ("unload", "LEFT_FOOT"), ("unload", "RIGHT_FOOT")):
            if (backend,task,foot) not in valid: errors.append(f"missing sealed integrated {backend}/{task}/{foot}")
    return errors


def action_authority_errors(descriptor, trials, *, verified_receipts):
    required=set(contract()["action"]["required_coordinates"])
    errors=[]
    if not required<=set(descriptor.get("coordinates",())):errors.append("interface lacks lateral/unload/clearance authority")
    if any(descriptor.get(k) is not False for k in ("writes_physical_root_pose","applies_root_wrench","attaches_feet","injects_planned_reactions")):
        errors.append("unsafe or undeclared action application")
    controller_id = descriptor.get("id")
    if not isinstance(controller_id, str) or not controller_id.strip():
        return errors + ["missing explicit controller ABI"]
    valid = [trial for trial in trials if trial.get("receipt_id") in verified_receipts
             and trial.get("controller_abi") == controller_id and trial.get("task") == "unload"
             and not physical_trial_errors(trial)]
    for foot in FEET:
        if not any(trial["target_foot"] == foot for trial in valid):
            errors.append("missing integrated unloading authority for " + foot)
    for direction in (-1,1):
        observed=False
        for trial in valid:
            if trial.get("authority_direction") != direction: continue
            delta=trial.get("measured_lateral_displacement_m")
            if _finite(delta) and direction*delta>=.005:observed=True
        if not observed:errors.append(f"missing integrated lateral response direction {direction}")
    return errors


def training_layouts(candidates, qualified_geometry_ids, *, stage, competence=None, task="unload"):
    """Return exact qualified training geometry only; held-out layouts never sample."""
    candidates = tuple(candidates)
    assert_layout_split(candidates)
    if task not in ("unload", "redistribution"): raise ValueError("Unknown qualified curriculum task")
    if stage not in ("anchor", "layout_family", "qualified_randomization"): raise ValueError("Unknown curriculum stage")
    chosen = [x for x in candidates if x["partition"] == "train" and x["geometry_id"] in qualified_geometry_ids]
    if stage == "anchor":
        return [x for x in chosen if x["region_id"] == "anchor15" and x["randomization_seed"] is None]
    rule = contract()["curriculum"]["expand_after"]
    for foot in FEET:
        result = (competence or {}).get(foot, {})
        rate_key = "valid_unload_rate" if task == "unload" else "valid_redistribution_rate"
        episodes, rate = result.get("episodes"), result.get(rate_key)
        if (type(episodes) is not int or episodes < rule["minimum_validation_episodes_per_target_foot"]
                or not _finite(rate) or not rule["minimum_valid_unload_success_rate_each_foot"] <= rate <= 1.):
            raise ValueError("Validate genuine left AND right competence before expanding layouts")
    seeds = {x["geometry_id"] for x in chosen if x["randomization_seed"] is None}
    if len(seeds) < 2: raise ValueError("Two physically qualified training layouts required for family learning")
    if stage == "layout_family": return [x for x in chosen if x["randomization_seed"] is None]
    return [x for x in chosen if x["randomization_seed"] is None or x["parent_geometry_id"] in seeds]


def relative_geometry_goal(scene, root_position, root_rotation, contact_state, target_foot, goal):
    """86-feature extension only; full policy also needs body/controller state."""
    if target_foot not in FEET or len(goal) != 4 or any(not _finite(v) for v in goal): raise ValueError("Explicit foot and finite task goal required")
    if len(root_position) != 3 or len(root_rotation) != 3 or any(len(row) != 3 for row in root_rotation): raise ValueError("Body frame shape mismatch")
    if any(not _finite(v) for v in root_position) or any(not _finite(v) for row in root_rotation for v in row): raise ValueError("Nonfinite body frame")
    r = root_rotation
    if any(abs(sum(r[k][i]*r[k][j] for k in range(3))-(1. if i==j else 0.))>1e-6 for i in range(3) for j in range(3)):
        raise ValueError("Body rotation must be orthonormal")
    determinant=sum(r[0][i]*(r[1][(i+1)%3]*r[2][(i+2)%3]-r[1][(i+2)%3]*r[2][(i+1)%3]) for i in range(3))
    if abs(determinant-1)>1e-6:raise ValueError("Body frame must be a proper rotation")
    if not 0<=goal[0]<=1 or goal[1]<0 or goal[2]<=0:raise ValueError("Invalid support/clearance/duration goal")
    def body(v): return [sum(r[k][i]*v[k] for k in range(3)) for i in range(3)]
    regions = {x["id"]:x for x in scene["contact_regions"]}; features=[]
    for limb in LIMBS:
        row=regions[scene["start_configuration"][limb]];normal=row["normal"]
        if len(normal)!=3 or any(not _finite(v) for v in normal) or abs(sum(v*v for v in normal)-1)>1e-6:
            raise ValueError("Declared unit surface normal required")
        if limb.endswith("HAND"):
            support=normal;size=[row["radius"]]*3;offset=row["radius"]+.006;shape=[1.,0.]
        else:
            if row.get("half_size") is None: raise ValueError("Stage2 seed supports require declared BOX footholds")
            up=[(1. if i==2 else 0.)-normal[2]*normal[i] for i in range(3)];length=math.sqrt(sum(v*v for v in up))
            if length<1e-8:raise ValueError("Unsupported unresolved support plane")
            support=[v/length for v in up];size=row["half_size"];offset=size[2]+.011;shape=[0.,1.]
        anchor=[row["position"][i]+offset*support[i] for i in range(3)]
        features+=body([anchor[i]-root_position[i] for i in range(3)])+body(normal)+body(support)+list(size)+shape
    for limb in LIMBS:
        c=contact_state[limb];force=c["force_world"]
        if type(c["present"]) is not bool or type(c["valid"]) is not bool or len(force)!=3 or any(not _finite(v) for v in (*force,c["slip_m_s"])):
            raise ValueError("Measured contact state shape/availability mismatch")
        features += [float(c["present"]),float(c["valid"]),*body(force),c["slip_m_s"]]
    features += [float(target_foot==foot) for foot in FEET]+list(goal)
    if len(features)!=86 or any(not _finite(v) for v in features):raise ValueError("Stage2 geometry-goal ABI mismatch")
    return features


def summarize_evaluations(episodes, training_geometry_ids, test_geometry_ids, *, frozen_policy_sha256=None, verified_receipts=()):
    """Caller must bind each (receipt_id, episode_id) to its exact sealed episode."""
    training_geometry_ids, test_geometry_ids = set(training_geometry_ids), set(test_geometry_ids)
    if set(training_geometry_ids)&set(test_geometry_ids):raise ValueError("Seen/test geometry overlap")
    if frozen_policy_sha256 is not None and (not isinstance(frozen_policy_sha256,str) or len(frozen_policy_sha256)!=64
            or any(c not in "0123456789abcdef" for c in frozen_policy_sha256)):
        raise ValueError("Bind the exact frozen policy SHA256 before generalization evaluation")
    groups={}
    episode_ids = set()
    numeric_metrics = ("upper_effort_integral_s", "absolute_arm_RMS_Nm", "total_effort_integral_s",
                       "leg_effort_integral_s", "waist_effort_integral_s", "work_J", "jerk_integral_rad2_s5", "duration_s")
    metric_keys = (*numeric_metrics, "contact_forces_world_N", "unload_window", "stable_fraction", "valid_support_fraction", "slip_max_m_s",
                   "physical_failures", "operational_aborts", "ROM_violations", "torque_violations", "hand_capacity_violations", "unintended_contacts")
    for trial in episodes:
        episode = (trial.get("receipt_id"), trial.get("episode_id"))
        if any(not isinstance(value, str) or not value.strip() for value in episode):
            raise ValueError("Explicit sealed receipt and episode identities required")
        if episode in episode_ids: raise ValueError("Repeated evaluation episode")
        episode_ids.add(episode)
        identity,foot=trial["geometry_id"],trial.get("target_foot")
        if foot not in FEET:raise ValueError("Evaluate both target feet explicitly")
        split="seen" if identity in training_geometry_ids else "unseen" if identity in test_geometry_ids else "unregistered"
        key=(split,identity,foot);group=groups.setdefault(key,dict(split=split,geometry_id=identity,target_foot=foot,attempts=0,successes=0,
            verified_attempts=0,verified_successes=0,failures=[],episode_metrics=[]))
        errors=physical_trial_errors(trial);group["attempts"]+=1
        if trial.get("task") != "unload": errors.append("evaluation requires actual unloading")
        if split == "unregistered": errors.append("unregistered layout")
        authenticated=bool(frozen_policy_sha256 and trial.get("policy_sha256")==frozen_policy_sha256 and trial.get("receipt_id") in verified_receipts)
        group["verified_attempts"]+=int(authenticated)
        complete=all(_finite(trial.get(k)) and trial[k]>=0 for k in numeric_metrics)
        forces=trial.get("contact_forces_world_N")
        complete &= isinstance(forces,(list,tuple)) and len(forces)==4 and all(
            isinstance(row,(list,tuple)) and len(row)==3 and all(_finite(v) for v in row) for row in forces)
        group["episode_metrics"].append(dict(receipt_id=episode[0], episode_id=episode[1], authenticated=authenticated,
            errors=errors, metrics_complete=complete, metrics={k: trial.get(k) for k in metric_keys}))
        if errors:group["failures"].append(errors);continue
        group["successes"]+=1
        group["verified_successes"]+=int(authenticated and complete)
    for group in groups.values():
        group["success_rate"] = group["successes"] / group["attempts"]
        group["verified_success_rate"] = group["verified_successes"] / group["verified_attempts"] if group["verified_attempts"] else None
    unseen=[g for g in groups.values() if g["split"]=="unseen"]
    both=bool(test_geometry_ids) and all(any(g["geometry_id"]==identity and g["target_foot"]==f and g["verified_successes"]>0
        for g in unseen) for identity in set(test_geometry_ids) for f in FEET)
    enough_train=len(set(training_geometry_ids))>=2
    claim="unseen_layout_unloading_observed" if enough_train and both else "fixed_layout_only" if any(g["split"]=="seen" and g["successes"] for g in groups.values()) else "not_demonstrated"
    rule=contract()["curriculum"]["expand_after"]
    objective=enough_train and both and all(any(g["geometry_id"]==identity and g["target_foot"]==foot
        and g["verified_attempts"]>=rule["minimum_validation_episodes_per_target_foot"]
        and g["verified_successes"]/g["verified_attempts"]>=rule["minimum_valid_unload_success_rate_each_foot"]
        for g in unseen) for identity in set(test_geometry_ids) for foot in FEET)
    return dict(groups=list(groups.values()),claim="layout_generalization_demonstrated" if objective else claim,
        layout_generalization_objective_met=bool(objective),
        contact_force_order=list(LIMBS),
        scope="Conditional on independently qualified exact layouts and supervisor-verified receipts; this helper grants no execution or physics authority")
