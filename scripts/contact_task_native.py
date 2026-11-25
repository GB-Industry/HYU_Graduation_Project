"""H8 Native physics, shared by supervised and independent local execution.

Import is stdlib/NumPy only. The historical run() retains its launcher's external
integration counter. run_physical() counts direct integrations locally, without
an account, integration fence, root correction or injected support reactions.
"""
from contextlib import nullcontext
from copy import deepcopy
from functools import cache
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys
import time
from types import ModuleType

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DT = .002
PREPARATION_INTERVALS = 1250
ALLOCATION_PERIOD = 50
DECISION_INTERVALS = 100
# Preserve Stage 2 / support.py's stricter Native loaded-foot cutoff and sensor
# friction tolerance (N). GPU task policy uses 1e-4 separately, not shared epsilons.
FORCE_TOLERANCE = 1e-6
ACTION_SCALE = .25
REFERENCE_TAU_S = 1.5
LIMBS = ("LEFT_HAND", "RIGHT_HAND", "LEFT_FOOT", "RIGHT_FOOT")
ALLOCATOR_ORDER = (2, 3, 0, 1)
RATES = np.array([.025, .015, .02, .1, .35, .015, .015, -.5, 0.])
BOUNDS = np.array([[-.1, .1], [-.05, .05], [-.08, .08], [-.2, .2], [0., 1.],
    [0., .03], [-.04, .04], [0., 1.], [-1., 1.]])


@cache
def _api():
    # The public package initializer imports engines. Pure preflight must not.
    name = "_contact_task_native_pure"
    package = ModuleType(name)
    package.__path__ = [str(ROOT / "src/boulder_v1")]
    sys.modules[name] = package
    return tuple(importlib.import_module(name + "." + module) for module in
        ("contact_task", "contact_task_layout", "contact_task_posture", "contact_task_edge"))


def _backend():
    from scripts import stage2_native
    from boulder_v1.contact_task_layout import make_fixture
    from boulder_v1.contact_task_edge import make_fixture as make_edge_fixture
    from boulder_v1.contact_task_contact import make_fixture as make_contact_fixture
    from boulder_v1.grasp import AttachmentStateError
    backend = stage2_native._backend()
    backend.make_fixture, backend.make_edge_fixture = make_fixture, make_edge_fixture
    backend.make_contact_fixture = make_contact_fixture
    backend.AttachmentStateError = AttachmentStateError
    return backend


def _positive_action(arrays, feedback, controller="task_space"):
    _brake_api().action_contract(controller)
    if controller in (_stance_api().TARGET_MODE, _stance_api().REACH_MODE):
        return _stance_api().positive_action(arrays, feedback, mode=controller, xp=np)
    shared = _brake_api() if controller in (_brake_api().MODE, _stance_api().MODE) else importlib.import_module(_api()[0].__package__ + ".contact_task_control")
    return shared.positive_action(arrays, feedback, xp=np)


@cache
def _brake_api():
    return importlib.import_module(_api()[0].__package__ + ".contact_task_brake")


@cache
def _stance_api():
    return importlib.import_module(_api()[0].__package__ + ".contact_task_stance")


def _stance_diagnostics(b, model, endpoint, reference, rate, target):
    """Endpoint scratch only: subtreeVel must never mutate the live owner."""
    b.mujoco.mj_subtreeVel(model, endpoint)
    root = model.body("climber_root").id
    qi = model.jnt_qposadr[model.actuator_trnid[:, 0]]
    vi = model.jnt_dofadr[model.actuator_trnid[:, 0]]
    feet = [model.geom(name.lower()+"_geom").id for name in LIMBS[2:]]
    return dict(endpoint_qacc=endpoint.qacc.copy(), qfrc_bias=endpoint.qfrc_bias.copy(),
        qfrc_passive=endpoint.qfrc_passive.copy(), qfrc_constraint=endpoint.qfrc_constraint.copy(),
        reference=reference.copy(), reference_rate=rate.copy(), mapper_target_reference=np.asarray(target).copy(),
        tracking_error_rad=reference-endpoint.qpos[qi], tracking_rate_error_rad_s=rate-endpoint.qvel[vi],
        foot_geom_centers_world_m=endpoint.geom_xpos[feet].copy(),
        foot_geom_rotations=endpoint.geom_xmat[feet].reshape(2, 3, 3).copy(),
        subtree_com_world_m=endpoint.subtree_com[root].copy(),
        subtree_linear_velocity_m_s=endpoint.subtree_linvel[root].copy(),
        subtree_angular_momentum=endpoint.subtree_angmom[root].copy())


def _stance_support_torque(b, model, pre, sample, feet, shoes, moving, enabled):
    """Actual PRE END Jacobians; only actuated hinge torques leave this helper."""
    dofs = model.jnt_dofadr[model.actuator_trnid[:, 0]]
    loaded = np.asarray(sample["sole_loads_N"])
    mask = (np.asarray(sample["support_valid"], bool)[2:] & np.isfinite(loaded) & (loaded > 5.)
        & (np.arange(2)+2 != moving) & enabled & sample["finite"]
        & sample["loaded_contacts_valid"] & sample["slip_valid"])
    torque, force, moment = np.zeros(25), np.zeros((2, 3)), np.zeros((2, 3))
    for foot, limb in enumerate(LIMBS[2:]):
        if not mask[foot]:
            continue
        geom = model.geom(limb.lower()+"_geom")
        point = np.asarray(pre.site(limb.lower()+"_site").xpos)
        jv, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        b.mujoco.mj_jac(model, pre, jv, jr, point, int(geom.bodyid[0]))
        force[foot], moment[foot] = _stance_api().support_wrench(point, feet[foot],
            np.asarray(pre.geom_xmat[geom.id]).reshape(3, 3), shoes[foot], jv @ pre.qvel, jr @ pre.qvel, True)
        torque += jv[:, dofs].T @ force[foot]+jr[:, dofs].T @ moment[foot]
    return torque, dict(sole_impedance_enabled=mask, sole_impedance_force_world_N=force,
        sole_impedance_moment_world_Nm=moment, sole_impedance_torque_Nm=torque.copy())


def _load_bank(c, supervisor):
    """Authenticate only a sealed producer in the current contact-task account."""
    from scripts.contact_task_worker import AUTHORITIES, load_bank
    identity = getattr(supervisor, "authorization_id", None)
    worker = AUTHORITIES.get(identity) if isinstance(identity, str) else None
    rules = getattr(supervisor, "rules", None)
    if (worker is None or getattr(supervisor, "worker_module", None) != worker
            or not isinstance(rules, dict) or rules.get("authorization_id") != identity
            or rules.get("worker_module") != worker):
        raise ValueError("Require the current contact-task supervisor/account")
    # The worker verifies seals and runs its backend-free strict _bank_identity,
    # including the dedicated edge factory, before this owner spends an episode.
    # Explicit authorities use this API with the unchanged current supervisor;
    # the autonomous facade exposes run(), not a separate load_bank() API.
    return load_bank(c, supervisor)


def integrate_commands(command, action, task, controller="task_space"):
    command, action = np.asarray(command, float), np.asarray(action, float)
    if (command.shape != (9,) or action.shape != (9,) or not np.isfinite([command, action]).all()
            or np.any(np.abs(action) > 1.) or np.any(command < BOUNDS[:, 0]) or np.any(command > BOUNDS[:, 1])):
        raise ValueError("Require nine bounded finite task-space commands/actions")
    result = np.clip(command + DT * RATES * action, BOUNDS[:, 0], BOUNDS[:, 1])
    if controller in (_stance_api().TARGET_MODE, _stance_api().REACH_MODE):
        result[7] = _stance_api().integrate_support_target(command[7], action[7], DT)
    can_grip = task["operation"] in ("release", "transfer") and task["moving_limb"] in LIMBS[:2]
    result[8] = action[8] if can_grip else 0.
    if task["moving_limb"] is None:
        result[4:7], result[7] = 0., 1.
    return result


def _stable(velocity):
    v = np.asarray(velocity)
    return bool(np.isfinite(v).all() and np.linalg.norm(v[:3]) <= .02
        and np.linalg.norm(v[3:6]) <= .05 and np.max(np.abs(v[6:]), initial=0.) <= .1)


def support_valid(sample, required, source=None):
    mask = np.asarray(required, bool)
    return bool(mask.shape == (4,) and np.all(np.asarray(sample["support_valid"]) | ~mask)
        and sample["finite"] and not sample["unintended_contacts"] and sample["slip_valid"]
        and sample["loaded_contacts_valid"]
        and (source is None or all(not mask[i] or sample["active_hold_ids"][i] == source[l]
            for i, l in enumerate(LIMBS))))


def released(sample, moving):
    """Force relief is never equality detachment or geometric separation."""
    if moving < 0:
        return False
    values = [sample[k][moving] for k in ("source_gap_m", "loads_N", "resultant_N")]
    clear = (np.isfinite(values).all() and values[0] > .0002 and 0 <= values[1] <= 1.
        and 0 <= values[2] <= 1. and sample["collision_counts"][moving] == 0
        and sample["assembled_counts"][moving] == 0)
    if moving < 2:
        clear = clear and sample["hand_active_counts"][moving] == 0 and sample["hand_rows"][moving] == 0
    else:
        clear = clear and 0 <= sample["sole_loads_N"][moving - 2] <= 1.
    return bool(clear)


def forbidden_recontact(sample, forbidden):
    forbidden = np.asarray(forbidden, bool)
    counts, gaps = np.asarray(sample["hold_contact_counts"]), np.asarray(sample["hold_gaps_m"])
    if forbidden.shape != (4, 8) or counts.shape != forbidden.shape or gaps.shape != forbidden.shape:
        raise ValueError("Require per-limb H8 forbidden/contact/gap arrays")
    return bool(np.any(forbidden & ((counts > 0) | ~np.isfinite(gaps) | (gaps <= 0))))


def update_evidence(task, old, applied, endpoint, stable):
    """Applied/end contacts plus actual PRE/end root queries, never virtual roots."""
    api = _api()[0]
    task = api.validate_task(task)
    moving = LIMBS.index(task["moving_limb"]) if task["moving_limb"] else -1
    required = [l in task["required_during"] for l in LIMBS]
    valid = all(support_valid(s, required, task["source_contacts"]) for s in (applied, endpoint))
    ready = valid and stable
    source = [task["source_contacts"][l] for l in LIMBS]
    all_source = ready and all(all(s["active_hold_ids"][i] == source[i] and s["support_valid"][i]
        for i in range(4)) for s in (applied, endpoint))
    separated_now = moving >= 0 and all(released(s, moving) for s in (applied, endpoint))
    separated = old.get("released", False) or separated_now
    baseline = old.get("baseline_N")
    if baseline is None:
        baseline = float(applied["loads_N"][moving]) if moving >= 0 else 0.
    loads = np.asarray([s["loads_N"][moving] for s in (applied, endpoint)])
    ratio = (float(loads.max()) / baseline if moving >= 0 and np.isfinite(loads).all()
        and np.all(loads >= 0) and math.isfinite(baseline) and baseline > 0 else None)
    relief = ratio is not None and math.isfinite(ratio) and 0 <= ratio <= .5
    landed = (separated and moving >= 0 and all(s["support_valid"][moving]
        and s["active_hold_ids"][moving] == task["target_hold"]
        and s["target_distance_m"] <= task["target_tolerance_m"] for s in (applied, endpoint)))
    landing_ticks = old.get("landing_ticks", 0) + 1 if landed and valid else 0
    landing_s = max(0, landing_ticks - 1) * DT
    op = task["operation"]
    desired = all(all(s["active_hold_ids"][LIMBS.index(l)] == h
        and s["support_valid"][LIMBS.index(l)] for l, h in task["desired_after"].items())
        for s in (applied, endpoint))
    feasible = all(s.get("target_reference_feasible") is True for s in (applied, endpoint))
    inside = []
    for sample in (applied, endpoint):
        region, position = task["root_region"], np.asarray(sample.get("root_position"))
        inside.append(region is None or bool(position.shape == (3,) and position.dtype.kind in "fi"
            and np.isfinite(position).all() and np.all(position >= np.asarray(region["center_m3"]) - region["half_size_m3"])
            and np.all(position <= np.asarray(region["center_m3"]) + region["half_size_m3"])))
    # Source readiness is independent of geometric goal acquisition. Only this
    # simultaneous goal clock is passed to the pure qualification predicate.
    goal = ready and desired and all(inside) and (op not in ("prepare", "unload", "release") or feasible)
    if op == "unload":
        goal = goal and all_source and relief and not separated
    elif op == "release":
        goal = goal and separated_now and ratio is not None and 0 <= ratio <= task["desired_force_ratio"]
    elif op == "transfer":
        goal = goal and landed
    else:
        goal = goal and all_source and not separated
    source_ticks = old.get("source_ticks", 0) + 1 if all_source else 0
    task_ticks = old.get("task_ticks", 0) + 1 if goal else 0
    window = max(0, task_ticks - 1) * DT
    # Landing/load and stable task windows run concurrently, both starting at
    # zero on their first sample. Instability resets only the stable window.
    load_qualified = op != "transfer" or moving < 2 or landing_s >= 2.
    qualified = goal and load_qualified and all(api.task_satisfied(task, active_contacts=dict(zip(LIMBS, s["active_hold_ids"])),
        force_ratio=ratio, stable_window_s=window,
        source_released=bool(separated_now if op == "release" else separated),
        target_distance_m=s["target_distance_m"], target_reference_feasible=feasible,
        root_position=s.get("root_position")) for s in (applied, endpoint))
    phase = "stable" if qualified else "landed" if landed else "released" if separated_now else "unloaded" if relief and valid else "prepare"
    return dict(valid=valid, stable=stable, ready=ready, released=separated, released_now=separated_now,
        landed=landed, acquired=landed and (moving < 2 or landing_s >= .1),
        landing_ticks=landing_ticks, landing_window_s=landing_s, baseline_N=baseline, force_ratio=ratio,
        source_ticks=source_ticks, task_ticks=task_ticks, source_window_s=max(0, source_ticks - 1) * DT,
        task_window_s=window, task_qualified=bool(qualified), phase=phase,
        target_reference_feasible=feasible,
        applied_target_reference_feasible=applied.get("target_reference_feasible") is True,
        endpoint_target_reference_feasible=endpoint.get("target_reference_feasible") is True,
        applied_root_region_inside=bool(inside[0]), endpoint_root_region_inside=bool(inside[1]))


def grip_lifecycle(manager, scene, task, grip, separated, distance):
    """Only the real manager may detach/admit the selected hand; feet are observed."""
    moving = task["moving_limb"]
    if moving not in LIMBS[:2] or task["operation"] not in ("release", "transfer"):
        return False
    limb = next(l for l in scene.start_configuration if l.value == moving)
    if grip < -.5:
        return manager.detach(limb)
    if (task["operation"] == "transfer" and grip > .5 and separated and math.isfinite(distance)
            and distance <= .001 and not manager.is_attached(limb)):
        return manager.attach(limb, scene.region(task["target_hold"]))
    return False


def _measure(b, model, data, scene, manager, task, groups):
    from scripts import stage2_native as base
    holds = tuple(r.id for r in scene.contact_regions)
    limbs = [b.Limb(n) for n in LIMBS]
    feet = manager.foot_sensor.measure(model, data, scene, fresh=False)
    attachments = manager.active_attachments()
    current = {l: (attachments[l].region.id if l in attachments else
        feet[l].primary_region if l.is_foot and feet[l].primary_region in holds else task["source_contacts"][l.value])
        for l in limbs}
    sample = base._measure(b, model, data, scene, manager, current, groups)
    for row in sample["native_contacts"]:
        row["friction_coefficient"] = float(min(data.contact[row["index"]].friction[:2]))
    allowed = {frozenset((l.value.lower() + "_geom", "geom_" + task["source_contacts"][l.value])) for l in limbs}
    if task["moving_limb"]:
        allowed.add(frozenset((task["moving_limb"].lower() + "_geom", "geom_" + task["target_hold"])))
    sample["unintended_contacts"] = b._unexpected_loaded_contacts(model, data, allowed)
    contacts = np.zeros((4, len(holds)), int)
    collisions, assembled = np.zeros(4, int), np.zeros(4, int)
    for row in sample["native_contacts"]:
        pair = row["geom_ids"]
        for i, limb in enumerate(limbs):
            for side in (0, 1):
                if pair[side] in groups[limb]:
                    collisions[i] += 1
                    assembled[i] += int(row["assembled"])
                    name = model.geom(pair[1 - side]).name
                    if name.startswith("geom_") and name[5:] in holds:
                        contacts[i, holds.index(name[5:])] += 1
    gaps = np.zeros((4, len(holds)))
    for i, limb in enumerate(limbs):
        shoe = model.geom(limb.value.lower() + "_geom")
        for h, hold in enumerate(holds):
            other = model.geom("geom_" + hold)
            gaps[i, h] = (base.box_gap(data.geom_xpos[shoe.id], data.geom_xmat[shoe.id].reshape(3, 3), shoe.size,
                data.geom_xpos[other.id], data.geom_xmat[other.id].reshape(3, 3), other.size) if limb.is_foot
                and scene.region(hold).half_size is not None else float(b.mujoco.mj_geomDistance(
                    model, data, shoe.id, other.id, 1., np.zeros(6))))
    hand_counts, hand_rows = [], []
    for limb in limbs[:2]:
        equalities = [eid for eid, att in manager._constraints.items() if att.limb == limb]
        hand_counts.append(sum(bool(data.eq_active[e]) for e in equalities))
        hand_rows.append(sum(data.efc_type[r] == b.mujoco.mjtConstraint.mjCNSTR_EQUALITY
            and int(data.efc_id[r]) in equalities for r in range(data.nefc)))
    valid = np.asarray(sample["support_valid"], bool)
    for i in range(2):
        valid[i] &= hand_counts[i] == 1 and hand_rows[i] == 3
    active = [current[l] if valid[i] else None for i, l in enumerate(limbs)]
    loads = np.array([sample["hands"][l]["load_N"] if l.is_hand else sample["feet"][l]["all_normal_N"] for l in limbs])
    sole, edge = [], {}
    weight = float(model.body_subtreemass[model.body("climber_root").id]) * np.linalg.norm(model.opt.gravity)
    for limb in limbs[2:]:
        shoe = model.geom(limb.value.lower() + "_geom")
        points = [p for p in feet[limb].contacts if p.admissible and p.region_id == current[limb]]
        xyz = np.asarray([p.point for p in points]).reshape(-1, 3)
        normals = np.asarray([p.normal_force for p in points])
        local = ((xyz - data.geom_xpos[shoe.id]) @ data.geom_xmat[shoe.id].reshape(3, 3)) / shoe.size
        sole.append(float(normals[(local[:, 2] <= -.8) & (normals > 0)].sum()))
        if task.get("edge_probe", {}).get("limb") == limb.value:
            edge = _api()[3].edge_measurement(xyz, normals, data.geom_xpos[shoe.id],
                data.geom_xmat[shoe.id].reshape(3, 3), shoe.size, task["edge_probe"], body_weight_N=float(weight),
                support_valid=bool(valid[LIMBS.index(limb.value)]),
                friction_valid=all(p.admissible and p.friction_utilization <= 1. + 1e-6 for p in feet[limb].contacts if p.normal_force > 1e-6),
                slip_m_s=feet[limb].tangential_speed, stable=_stable(data.qvel))
    positions = np.array([data.site(l.value.lower() + "_site").xpos.copy() for l in limbs])
    moving = LIMBS.index(task["moving_limb"]) if task["moving_limb"] else -1
    target = _api()[0].task_arrays([{k: v for k, v in task.items() if k != "edge_probe"}], scene, holds)["target_positions"][0]
    sample.update(support_valid=valid, active_hold_ids=active, current_intent=current,
        collision_counts=collisions, assembled_counts=assembled, hold_contact_counts=contacts, hold_gaps_m=gaps,
        source_gap_m=np.array([gaps[i, holds.index(task["source_contacts"][l])] for i, l in enumerate(LIMBS)]),
        loads_N=loads, resultant_N=np.linalg.norm(sample["external_world_on_actor_N"], axis=1),
        sole_loads_N=np.asarray(sole), hand_active_counts=np.asarray(hand_counts), hand_rows=np.asarray(hand_rows),
        limb_positions=positions, target_distance_m=float(np.linalg.norm(positions[moving] - target)) if moving >= 0 else 0.,
        slip_valid=all(f.measurement_valid and not f.slipping and math.isfinite(f.tangential_speed)
            and f.tangential_speed <= .01 for f in feet.values()),
        loaded_contacts_valid=not any(p.normal_force > FORCE_TOLERANCE and not p.admissible
            for foot in feet.values() for p in foot.contacts), edge=edge)
    sample["finite"] &= bool(np.isfinite(gaps).all() and np.isfinite(loads).all() and np.isfinite(positions).all())
    return sample


def _allocation(b, model, data, scene, manager, sample, active, cold_points, *, patch_center=False):
    """All actual contacts, fixed LF/RF/LH/RH blocks; disabled forces are zero."""
    active = np.asarray(active, bool)
    gravity = np.zeros(model.nv)
    for body in range(1, model.nbody):
        jac = np.zeros((3, model.nv))
        b.mujoco.mj_jacBodyCom(model, data, jac, None, body)
        gravity -= jac.T @ (model.body_mass[body] * model.opt.gravity)
    weight = -model.body_subtreemass[model.body("climber_root").id] * model.opt.gravity
    rows, points, nominal, feet, hands = [], [], [], {}, {}
    nf, nh = int(active[2:].sum()), int(active[:2].sum())
    for block, index in enumerate(ALLOCATOR_ORDER):
        limb = b.Limb(LIMBS[index])
        region = scene.region(sample["current_intent"][limb])
        point = np.asarray(cold_points[index]).copy()
        if active[index] and limb.is_foot:
            shoe = model.geom(limb.value.lower() + "_geom")
            eligible = [p for p in sample["feet"][limb]["sensor"].contacts if p.admissible
                and p.region_id == region.id and p.normal_force > 0]
            xyz = np.asarray([p.point for p in eligible], float).reshape(-1, 3)
            loads = np.asarray([p.normal_force for p in eligible], float)
            local = ((xyz - data.geom_xpos[shoe.id]) @ data.geom_xmat[shoe.id].reshape(3, 3)) / shoe.size
            bottom = local[:, 2] <= -.8
            if not len(xyz) or not np.isfinite(xyz).all() or not np.isfinite(loads).all():
                raise ValueError("Actual admissible sole point unavailable")
            point = (np.average(xyz[bottom], axis=0, weights=loads[bottom]) if not patch_center and loads[bottom].sum() > 5.
                else xyz.mean(axis=0))
            body = int(shoe.bodyid[0])
            feet[block] = (b.canonical_geometry(region).foot_surface_frame.rotation, min(1.8, region.friction))
            share = (.8 if nh else 1.) / max(nf, 1)
        elif active[index]:
            site = data.site(limb.value.lower() + "_site")
            point, body = site.xpos.copy(), int(model.site_bodyid[site.id])
            hands[block] = manager.grip_capacity(limb, region)
            share = (.2 if nf else 1.) / max(nh, 1)
        else:
            hands[block], share, body = 0., 0., 0
        jac = np.zeros((3, model.nv))
        if active[index]:
            b.mujoco.mj_jac(model, data, jac, None, point, body)
        rows.append(jac.T)
        points.append(point)
        nominal.extend(share * weight)
    jacobian = np.concatenate(rows, axis=1)
    dofs = model.jnt_dofadr[model.actuator_trnid[:, 0]]
    limits = model.actuator_gear[:, 0] * np.minimum(-model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
    forces, diagnostics = b.allocate_support_forces(jacobian[:6], gravity[:6], nominal,
        foot_constraints=feet, hand_capacities=hands, motor_rows=jacobian[dofs], motor_bias=gravity[dofs], motor_limits=limits)
    forces = np.asarray(forces).reshape(4, 3)
    if np.any(forces[~active[list(ALLOCATOR_ORDER)]] != 0.):
        raise ValueError("Disabled support force is not exactly zero")
    torque = gravity[dofs] - jacobian[dofs] @ forces.ravel()
    if not np.isfinite(torque).all() or np.any(np.abs(torque) > limits):
        raise ValueError("Support allocation exceeded original motor capability")
    return torque, dict(active_mask=active, support_order=[LIMBS[i] for i in ALLOCATOR_ORDER],
        points_world_m=points, nominal_forces_world_N=np.asarray(nominal).reshape(4, 3),
        planned_forces_world_N=forces, diagnostics=diagnostics, scope="estimates_only_no_reaction_injection")


def _json(value):
    from scripts.stage2_native import _json as convert
    return convert(value)


def _write(path, value):
    with Path(path).open("x") as stream:
        stream.write(json.dumps(_json(value), indent=2, allow_nan=False) + "\n")


def _compact_sample(row):
    """Keep raw-interval metrics, not repeated rendering/contact-point geometry."""
    omitted = {"pre_qpos", "pre_qvel", "actual_qpos", "actual_qvel", "endpoint_qpos", "endpoint_qvel",
        "reference", "reference_rate", "motor_limits_Nm", "stance_diagnostics"}
    result = {k: v for k, v in row.items() if k not in omitted}
    for epoch in ("applied", "endpoint"):
        if epoch not in row:
            continue
        sample = row[epoch]
        result[epoch] = {k: v for k, v in sample.items() if k not in
            ("native_contacts", "limb_positions", "root_rotation", "hold_gaps_m", "hold_contact_counts", "feet")}
        result[epoch]["feet"] = {}
        for limb, foot in sample.get("feet", {}).items():
            summary = {k: v for k, v in foot.items() if k != "sensor"}
            sensor = foot.get("sensor")
            if sensor is not None:
                summary["sensor"] = {k: getattr(sensor, k) for k in ("measurement_valid", "supporting",
                    "slipping", "normal_force", "tangential_speed", "friction_utilization", "support_regions")}
            result[epoch]["feet"][limb] = summary
    return result


def edge_author(c, budget, output, supervisor):
    if c.get("operation") != "edge_author" or c.get("mode") != "pose_opt":
        raise ValueError("Edge authoring requires current POSE_OPT edge_author job")
    bank = _api()[3].author_bank(c, budget, _load_bank(c, supervisor))
    _write(Path(output) / "bank.json", bank)
    with (Path(output) / "model.xml").open("x") as stream:
        stream.write(bank["fixture_metadata"]["mjcf_xml"])
    return dict(complete=True, status="EDGE_REFERENCE_ADMITTED_UNQUALIFIED", physical_qualified=False,
        edge_probe=bank["edge_probe"], authoring=bank["authoring"], native_intervals=0)


def edge_native(c, budget, output, supervisor):
    return run(c, budget, output, supervisor)


def run(c, budget, output, supervisor):
    """One current job, one bound task, one cold candidate, no retry or reset."""
    from scripts.contact_task_worker import _policy_sampling
    _policy_sampling(c)
    if c.get("mode") != "native_qual" or c.get("operation") not in ("native", "edge_native"):
        raise ValueError("Require the current native_qual contact-task job")
    control = c.get("native_control", "positive")
    learned = control == "closed_loop"
    if (learned and not all(c.get(k) for k in ("checkpoint", "checkpoint_job", "trace_job"))
            or not learned and any(c.get(k) is not None for k in ("checkpoint", "checkpoint_job", "trace_job"))):
        raise ValueError("Require sealed new636 adapter export/checkpoint for closed_loop only; no legacy actor fallback")
    controller = c.get("controller", "task_space")
    _, active_actions = _brake_api().action_contract(controller)
    if (control not in ("zero", "positive", "closed_loop") or controller == "motor_rates" or c.get("perturb", False)
            or learned and controller not in ("task_space", _stance_api().TARGET_MODE, _stance_api().REACH_MODE)):
        raise ValueError("Require Native task-space controller; closed_loop supports only explicit legacy9 or target10 adapters, no perturbation")
    horizon = c.get("horizon_s", 12.)
    if controller == _stance_api().REACH_MODE:
        from scripts.contact_task_worker import _task_horizon
        _task_horizon(c)
    if type(horizon) not in (int, float) or horizon not in (10., 12., 20.):
        raise ValueError("Native task horizon must be exactly 10, 12 or 20 seconds plus 2.5s source preparation")
    if type(c.get("decisions")) is not int or c["decisions"] < math.ceil(horizon / (DT * DECISION_INTERVALS)):
        raise ValueError("Insufficient decisions for the actual .2s Native control cadence")
    job = budget.job
    intervals = PREPARATION_INTERVALS + round(horizon / DT)
    if (job["config"]["mode"] != "native_qual" or not 0 < job["runtime_cap_s"] <= 1800
            or not intervals <= job["quota"]["native_intervals"] <= 30000 or job["quota"]["episodes"] != 1):
        raise ValueError("Require Native runtime <=1800s and interval quota <=30000")
    api, layout, posture, _ = _api()
    bank = _load_bank(c, supervisor)
    from scripts.contact_task_worker import _physical_signature, _task_horizon
    physical_signature = _physical_signature(bank, horizon_s=_task_horizon(c))
    tasks = c.get("task_list")
    if type(tasks) is not list or len(tasks) != 1:
        raise ValueError("Supply exactly one task per Native episode")
    task = api.validate_task(tasks[0])
    bound = api.bind_task(task, bank["fixture_metadata"]["scene"])
    for key, expected in (("model_sha256", bank["model_xml_sha256"]),
                          ("profile_sha256", bank["fixture_metadata"]["profile_sha256"])):
        if bound["context"].get(key, expected) != expected:
            raise ValueError("Task context differs from actual bank XML/profile")
    arrays = api.task_arrays([task], bank["fixture_metadata"]["scene"], layout.HOLD_ORDER)
    candidate = c.get("candidate", 0)
    if type(candidate) is not int or not 0 <= candidate < len(bank["starts"]):
        raise ValueError("Invalid Native cold bank candidate")
    pose = bank["starts"][candidate]
    if pose["contacts"] != task["source_contacts"]:
        raise ValueError("Task source IDs differ from the actual cold candidate")
    if bank["controller"] != layout.contract()["controller"]:
        raise ValueError("Require original gains, .25 action, .8 feet prior and 50-interval allocation")
    reference_velocity_scale = bank["controller"]["reference_velocity_scale"]
    is_edge = c["operation"] == "edge_native"
    if is_edge != ("edge_probe" in bank) or is_edge and task["operation"] != "rest":
        raise ValueError("Edge Native requires an explicit authored edge bank and all-four rest task")
    if is_edge:
        probe = bank["edge_probe"]
        if (c.get("probe_limb") != {"LEFT_FOOT": "LF", "RIGHT_FOOT": "RF"}[probe["limb"]]
                or c.get("edge_side") != probe["side"] or c.get("edge_roll_deg") != probe["roll_deg"]):
            raise ValueError("Native edge request differs from its sealed probe")
    policy = policy_module = None
    target_learned = learned and controller in (_stance_api().TARGET_MODE, _stance_api().REACH_MODE)
    if learned:
        if target_learned:
            from scripts import contact_task_target_policy as policy_module
        else:
            from scripts import contact_task_policy as policy_module
        policy = policy_module.native_policy(c, budget, supervisor, bank)
    return _run_physical(bank, task, output, candidate=candidate, controller=controller,
        horizon_s=horizon, policy=policy, policy_module=policy_module, control=control,
        policy_info=getattr(policy, "metadata", None), runtime_s=job["runtime_cap_s"],
        budget=budget, legacy_config=c, physical_signature=physical_signature)


def run_physical(bank, task, output, *, candidate=0, controller="task_space_target",
                 horizon_s=12., policy=None, policy_module=None, policy_info=None,
                 control="positive", policy_sampling=None, policy_sampling_seed=None,
                 policy_sampling_std_scale=None, seed=0, cancel_check=None, runtime_s=1800.,
                 rest_start=None, sole_observer=None):
    """One cold Native episode, with local counters and no supervisor admission.

    A supplied actor always selects learned control. Independent random control
    is tanh(std_scale * standard_normal), with zero latent means and no actor or
    sensor feedback. Rich state/contact snapshots are saved every 20ms; motor,
    action and evidence metrics (including failed intervals) stay on the 2ms clock.
    The caller owns execution exclusivity and supplies an existing output directory.
    Local zero-control rest probes can supply an authored cold start and a read-only
    observer of the two actual sole solves; neither changes the compiled fixture.
    Supplied actors are already configured; explicit sampling settings must agree
    with their metadata, rather than silently relabeling or resampling an actor.
    """
    info = deepcopy(policy_info if policy_info is not None else getattr(policy, "metadata", {}))
    if policy_sampling is None:
        policy_sampling = info.get("policy_sampling", "mean")
    if policy_sampling == "gaussian":
        policy_sampling = "frozen_gaussian"
    if policy_sampling_seed is None:
        policy_sampling_seed = info.get("policy_sampling_seed")
    if policy_sampling_std_scale is None:
        policy_sampling_std_scale = info.get("policy_sampling_std_scale", 1.)
    if policy is not None:
        if not callable(policy):
            raise ValueError("Require a callable Native policy")
        control = "closed_loop"
        settings = dict(policy_sampling=policy_sampling, policy_sampling_seed=policy_sampling_seed,
            policy_sampling_std_scale=policy_sampling_std_scale)
        if any(k in info and info[k] != v for k, v in settings.items()):
            raise ValueError("Sampling settings differ from the supplied actor metadata")
        info.update(settings)
        if controller not in (_stance_api().TARGET_MODE, _stance_api().REACH_MODE):
            raise ValueError("Local learned Native requires the explicit target10/26 controller")
        if policy_module is None:
            from scripts import contact_task_target_policy as policy_module
    elif control not in ("zero", "positive", "random"):
        raise ValueError("Require a policy or independent zero/positive/random control")
    if (rest_start is not None or sole_observer is not None) and (
            control != "zero" or task.get("operation") != "rest" or controller != "task_space"
            or rest_start is not None and "edge_probe" in bank
            or sole_observer is not None and not callable(sole_observer)):
        raise ValueError("Cold rest probe hooks require zero-control task_space rest and no edge-bank start override")
    if controller == "motor_rates":
        raise ValueError("Require Native task-space control")
    if controller == _stance_api().REACH_MODE and horizon_s != 20.:
        raise ValueError("Reach20 requires horizon_s=20.0")
    if (type(horizon_s) not in (int, float) or not math.isfinite(horizon_s)
            or horizon_s <= 0 or not math.isclose(horizon_s / DT, round(horizon_s / DT), abs_tol=1e-9, rel_tol=0)):
        raise ValueError("Require a positive finite horizon on the 2ms clock")
    if type(runtime_s) not in (int, float) or not math.isfinite(runtime_s) or runtime_s <= 0:
        raise ValueError("Require a positive finite local runtime_s")
    if cancel_check is not None and not callable(cancel_check):
        raise ValueError("cancel_check must be callable")
    if (policy_sampling not in ("mean", "gaussian", "frozen_gaussian")
            or type(seed) is not int or not 0 <= seed <= 0xffffffff
            or policy_sampling_seed is not None and (type(policy_sampling_seed) is not int
                or not 0 <= policy_sampling_seed <= 0xffffffff)
            or type(policy_sampling_std_scale) not in (int, float)
            or not math.isfinite(policy_sampling_std_scale) or not .25 <= policy_sampling_std_scale <= 2.
            or policy is not None and (policy_sampling == "frozen_gaussian" and policy_sampling_seed is None
                or policy_sampling == "mean" and policy_sampling_std_scale != 1.)):
        raise ValueError("Invalid local sampling profile/uint32 seed/std scale")
    return _run_physical(bank, task, output, candidate=candidate, controller=controller,
        horizon_s=horizon_s, policy=policy, policy_module=policy_module, policy_info=info,
        control=control, runtime_s=runtime_s, cancel_check=cancel_check, seed=seed,
        random_std_scale=float(policy_sampling_std_scale), rest_start=rest_start, sole_observer=sole_observer)


def _run_physical(bank, task, output, *, candidate, controller, horizon_s, policy,
                  policy_module, policy_info, control, runtime_s, cancel_check=None,
                  seed=0, random_std_scale=1., budget=None, legacy_config=None,
                  physical_signature=None, rest_start=None, sole_observer=None):
    """The single numerical owner; optional budget hooks belong to old run only."""
    api, layout, posture, _ = _api()
    task = api.validate_task(task)
    bound = api.bind_task(task, bank["fixture_metadata"]["scene"])
    for key, expected in (("model_sha256", bank["model_xml_sha256"]),
                          ("profile_sha256", bank["fixture_metadata"]["profile_sha256"])):
        if bound["context"].get(key, expected) != expected:
            raise ValueError("Task context differs from actual bank XML/profile")
    arrays = api.task_arrays([task], bank["fixture_metadata"]["scene"], layout.HOLD_ORDER)
    if type(candidate) is not int or not 0 <= candidate < len(bank["starts"]):
        raise ValueError("Invalid Native cold bank candidate")
    pose = bank["starts"][candidate] if rest_start is None else rest_start
    if pose["contacts"] != task["source_contacts"]:
        raise ValueError("Task source IDs differ from the actual cold candidate")
    if bank["controller"] != layout.contract()["controller"]:
        raise ValueError("Require original gains, .25 action, .8 feet prior and 50-interval allocation")
    reference_velocity_scale = bank["controller"]["reference_velocity_scale"]
    _, active_actions = _brake_api().action_contract(controller)
    horizon, learned, is_edge = horizon_s, policy is not None, "edge_probe" in bank
    if is_edge and task["operation"] != "rest":
        raise ValueError("Edge Native requires an all-four rest task")
    target_learned = learned and controller in (_stance_api().TARGET_MODE, _stance_api().REACH_MODE)
    if target_learned and task["moving_limb"] in LIMBS[2:]:
        raise ValueError("Foot-moving Native636 observation clocks are not implemented")
    info = deepcopy(policy_info if policy_info is not None else getattr(policy, "metadata", {}))
    c = legacy_config or info
    from scripts.local_endpoint_intents import STAGED, precision_targets, staged_descriptor
    staged = budget is None and learned and info.get("abi") == STAGED
    if staged and (controller != _stance_api().REACH_MODE or task["operation"] != "transfer"
            or info.get("contracts", {}).get("environment", {}).get("controller", {}).get("endpoint_targets") != staged_descriptor()):
        raise ValueError("Require the exact staged Reach20 endpoint-intent contract")
    if physical_signature is None:
        physical_signature = api._digest(dict(model_xml_sha256=bank["model_xml_sha256"],
            physical_parameters=bank["physical_parameters"], controller=bank["controller"],
            edge_probe=bank.get("edge_probe"), clocks=[horizon, .02, DT, DT * DECISION_INTERVALS]))
    random_rng = np.random.Generator(np.random.PCG64(seed)) if control == "random" else None
    output = Path(output)
    if output != output.resolve() or not output.is_dir() or (output / "qualification.json").exists():
        raise ValueError("Require the current unsealed Native output directory")
    if budget is not None:
        budget.check()
        budget.charge("episodes")
    started = time.monotonic()
    # Only the historical wrapper enters its already-installed external guard.
    with budget.native_guard() if budget is not None else nullcontext():
        b = _backend()
        factory = b.make_contact_fixture if "contact_variant" in bank else b.make_edge_fixture if is_edge else b.make_fixture
        model, data, scene, profile, _, metadata = factory(bank, profile=None)
        effective_options = None
        if "contact_variant" in bank:
            from scripts.contact_task_worker import _pure
            effective_options = _pure().contact.effective_options(bank, model)
        elif "contact_adoption" in bank.get("edge_source_bank", {}):
            from scripts.contact_task_worker import _pure
            effective_options = _pure().contact.effective_options(bank["edge_source_bank"], model)
        if (json.loads(json.dumps(scene.to_dict())) != bank["fixture_metadata"]["scene"]
                or profile.to_dict() != bank["physical_parameters"]
                or hashlib.sha256(metadata["mjcf_xml"].encode()).hexdigest() != bank["model_xml_sha256"]
                or metadata["model_xml_sha256"] != bank["model_xml_sha256"]):
            raise ValueError("Reconstructed Native semantic scene/profile/XML differs from sealed bank")
        if tuple(r.id for r in scene.contact_regions) != layout.HOLD_ORDER:
            raise ValueError("Require all eight actual compiled H8 holds")
        joints = model.actuator_trnid[:, 0]
        qi, vi = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
        if ((model.nq, model.nv, model.nu) != (32, 31, 25) or model.opt.timestep != DT
                or not np.array_equal(qi, np.arange(7, 32)) or not np.array_equal(vi, np.arange(6, 31))):
            raise ValueError("Require original baseline25 motors on the 2ms Native clock")
        q0 = layout._vector(pose["qpos"], 32)
        limits = model.actuator_gear[:, 0] * np.minimum(-model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
        preload, fixed = (layout._vector(pose[k], 25) for k in ("preload", "stance_feedforward"))
        if np.any(np.abs(preload) > limits) or np.any(np.abs(fixed) > limits):
            raise ValueError("Source motor preload/feedforward exceeds original gear limits")
        intent = {b.Limb(l): h for l, h in task["source_contacts"].items()}
        reference, manager = b.initialize_static_reference(model, data, scene, profile, q0, intent)
        scene = manager.scene
        if not np.allclose(reference.qpos, q0, rtol=0, atol=1e-12):
            raise ValueError("Source capture changed the matched cold qpos")
        manager.enable_fatigue()
        cold = b.mujoco.MjData(model)
        cold.qpos[:] = q0
        b.mujoco.mj_kinematics(model, cold)
        hands = np.array([cold.site(n.lower() + "_site").xpos.copy() for n in LIMBS[:2]])
        normals = np.array([cold.site(n.lower() + "_site").xmat.reshape(3, 3)[:, 2].copy() for n in LIMBS[:2]])
        feet = np.array([cold.site(n.lower() + "_site").xpos.copy() for n in LIMBS[2:]])
        shoes = np.array([cold.geom(n.lower() + "_geom").xmat.reshape(3, 3).copy() for n in LIMBS[2:]])
        from scripts.stage2_native import _limb_geoms
        groups = {l: _limb_geoms(model, l) for l in intent}
        names = [model.joint(int(j)).name for j in joints]
        kp, kd = {}, {}
        for name in names:
            kind = name.removeprefix("left_").removeprefix("right_").split("_")[0]
            kp[name], kd[name] = b.IMPEDANCE_GAINS[kind]
        moving = int(arrays["moving_codes"][0])
        capture_region = (scene.region(task["target_hold"]) if budget is None and
                          os.environ.get("TRACK_A_CAPTURE_DIAGNOSTICS") == "1" and
                          task["operation"] == "transfer" and 0 <= moving < 2 else None)
        capture_limb = b.Limb(LIMBS[moving]) if capture_region is not None else None
        target_rotation = np.asarray(b.canonical_geometry(scene.region(task["target_hold"])).foot_frame.rotation) if moving >= 0 else np.eye(3)
        root_body = model.body("climber_root").id

        def target_evidence(d, reference):
            position = np.asarray(d.qpos[:3]).copy()
            rotation = np.asarray(d.xmat[root_body]).reshape(3, 3).copy()
            feasible = False
            if moving >= 0:
                result = posture.contact_task_endpoint(position, rotation, reference, moving,
                    hands, normals, feet, shoes, arrays["target_positions"][0], arrays["target_normals"][0],
                    target_rotation, model.jnt_range[joints], names, xp=np)
                feasible = bool(result.valid and result.valid_fraction == 1.)
            return dict(root_position=position, root_rotation=rotation, target_reference_feasible=feasible)

        measure_task = dict(task, edge_probe=bank["edge_probe"]) if is_edge else task
        prep_task = dict(schema="contact_task_v1", id="native_source_preparation", operation="rest", moving_limb=None,
            target_hold=None, source_contacts=task["source_contacts"], required_during=list(LIMBS),
            desired_after=task["source_contacts"], desired_force_ratio=1., stable_window_s=.5,
            target_tolerance_m=.01, target_landing_required=False, context={})
        if is_edge:
            prep_task["edge_probe"] = bank["edge_probe"]
        qref, vref = q0.copy(), np.zeros(31)
        command, action = np.zeros(9), np.zeros(active_actions)
        command[7] = 1.
        caches, plans = {}, {}
        cache_key, allocation_tick = None, -ALLOCATION_PERIOD
        forbidden = np.zeros((4, 8), bool)
        source_ids = arrays["source_ids"][0]
        preparation, evidence, records, allocations = {}, {}, [], []
        status, reason, integrated, decisions, edge_ticks = "RUNNING", "", 0, 0, 0
        inference_calls, observation_records, distribution_diagnostic_calls = 0, [], 0
        positive_brake_ready = False
        previous_action = np.zeros(26)
        policy_feedforward, policy_plan_valid = fixed.copy(), np.zeros(2, bool)
        previous_acceleration = None
        target_policy_state = None
        warnings = tuple(w.number for w in data.warning)
        data.ctrl[:] = preload / model.actuator_gear[:, 0]
        with (output / "model.xml").open("x") as stream:
            stream.write(metadata["mjcf_xml"])
        with (output / "native-samples.jsonl").open("x") as stream:
            for tick in range(PREPARATION_INTERVALS + round(horizon / DT)):
                if budget is not None:
                    budget.check()
                    if time.monotonic() - started >= min(runtime_s, 1800) - 5:
                        raise RuntimeError("Native time cap including cleanup reserve reached")
                elif cancel_check is not None and cancel_check():
                    status, reason = "CANCELLED", "Local cancellation requested"
                    break
                elif time.monotonic() - started >= runtime_s:
                    status, reason = "RUNTIME_LIMIT", "Local Native runtime_s reached"
                    break
                task_tick = tick - PREPARATION_INTERVALS
                scoring = task_tick >= 0
                active_task = measure_task if scoring else prep_task
                if task_tick == 0:
                    if preparation.get("task_window_s", 0.) < .5:
                        status, reason = "PHYSICAL_FAILURE", "Source preparation lacks uninterrupted all-four .5s stability"
                        if controller in _stance_api().MODES:
                            row = dict(interval_index=tick, task_interval_index=task_tick, stage="task",
                                native_start_s=float(data.time), integrated=False, stop_reason=reason,
                                ctrl=data.ctrl.copy(), eq_active=data.eq_active.copy())
                            try:
                                row["stance_diagnostics"] = _stance_diagnostics(b, model, b.fresh_data(model, data),
                                    qref[qi], vref[vi], qref[qi])
                            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as diagnostic_error:
                                row["stance_diagnostic_error"] = str(diagnostic_error)
                            stream.write(json.dumps(_json(row), allow_nan=False) + "\n")
                        break
                    caches, cache_key = {}, None
                before = float(data.time)
                row = dict(interval_index=tick, task_interval_index=task_tick if scoring else None,
                    stage="task" if scoring else "source_preparation", phase="unknown", native_start_s=before, integrated=False,
                    ctrl=data.ctrl.copy(), eq_active=data.eq_active.copy())
                mapped = None
                try:
                    decisions_guard = manager.evaluate_and_update()
                    if any(not d.maintain for d in decisions_guard.values()):
                        raise ValueError("Actual manager released an invalid/overloaded hand")
                    pre = b.fresh_data(model, data)
                    sample = _measure(b, model, pre, scene, manager, active_task, groups)
                    pre_goal = target_evidence(pre, qref[qi]) if scoring else dict(
                        root_position=pre.qpos[:3].copy(), target_reference_feasible=False)
                    if target_learned and task_tick == 0:
                        target_policy_state = policy_module.observation_state(task, bank, pre_goal,
                            controller=controller, horizon_s=horizon)
                    error = b._static_source_error(model, data)
                    b.validate_reference_pose(model, data.qpos)
                    if error or np.any(data.qfrc_applied) or np.any(data.xfrc_applied):
                        raise ValueError(error or "Undeclared external wrench")
                    required = np.array([l in active_task["required_during"] for l in LIMBS])
                    if not support_valid(sample, required, active_task["source_contacts"]):
                        raise ValueError("Required support or global loaded foot contact/friction/slip invalid before command")
                    if forbidden_recontact(sample, forbidden):
                        raise ValueError("Forbidden per-limb source recontact")
                    if scoring:
                        if task_tick % DECISION_INTERVALS == 0:
                            if budget is not None:
                                budget.charge("policy_decisions")
                            decisions += 1
                            feedback = dict(commands=command[None], cold_root_position=q0[None, :3],
                                root_position=pre.qpos[None, :3], reference_rate_max=np.array([np.max(np.abs(vref[vi]))]),
                                selected_load_N=np.array([max(evidence.get("selected_load_N", 0.),
                                    sample["resultant_N"][moving]) if moving >= 0 else 0.]),
                                selected_load_ratio=np.array([evidence.get("force_ratio") if evidence.get("force_ratio") is not None else 1.]),
                                required_support_valid=np.array([evidence.get("valid", False)]), stable=np.array([_stable(pre.qvel)]),
                                source_window_s=np.array([evidence.get("source_window_s", 0.)]),
                                released=np.array([evidence.get("released", False)]), landed=np.array([evidence.get("landed", False)]),
                                target_distance=np.array([sample["target_distance_m"]]),
                                selected_attached=np.array([sample["hand_active_counts"][moving] == 1 if 0 <= moving < 2
                                    else sample["support_valid"][moving] if moving >= 2 else False]),
                                task_window_s=np.array([evidence.get("task_window_s", 0.)]),
                                target_reference_feasible=np.array([evidence.get("target_reference_feasible", False)
                                    and pre_goal["target_reference_feasible"]], dtype=bool),
                                moving_limb_points=sample["limb_positions"][None], limb_positions=sample["limb_positions"][None])
                            if arrays["root_region_required"][0]:
                                feedback["rest_region_center"] = arrays["root_region_centers"]
                            if controller == _stance_api().REACH_MODE:
                                feedback["selected_source_gap_m"] = np.array([min(s["source_gap_m"][moving]
                                    for s in (sample, applied, end)) if moving >= 0 else 0.])
                            if control == "positive":
                                if controller in (_brake_api().MODE, *_stance_api().MODES):
                                    feedback["positive_brake_ready"] = np.array([positive_brake_ready], dtype=bool)
                                carrier_action = np.asarray(_positive_action(arrays, feedback, controller))
                                if carrier_action.shape != (1, 26) or not np.isfinite(carrier_action).all():
                                    raise ValueError("Shared positive controller must return the finite task-space 26-carrier ABI")
                                action = carrier_action[0, :active_actions]
                            elif learned:
                                policy_state = dict(evidence=evidence, ticks=task_tick,
                                    commands=command.copy(), reference=qref[qi].copy(), rate=vref[vi].copy(),
                                    previous_action=previous_action.copy(), forbidden=forbidden.copy(),
                                    feedforward=policy_feedforward.copy(), plan_valid=policy_plan_valid.copy())
                                if target_learned:
                                    policy_state.update(target_policy_state)
                                observation = policy_module.native_observation(model, pre, scene, profile, manager,
                                    bank, pose, task, sample, policy_state)
                                if observation.shape != (636,) or not np.isfinite(observation).all():
                                    raise ValueError("Invalid current physical Native636 observation")
                                inference_calls += 1
                                snapshot = dict(interval_index=tick, task_interval_index=task_tick,
                                    inference_index=inference_calls, label="actual_current_physical_PRE_observation636",
                                    observation=observation.copy(), finite=True, action_valid=False)
                                if target_learned:
                                    snapshot.update(policy_sampling=c.get("policy_sampling", "mean"),
                                        policy_sampling_seed=c.get("policy_sampling_seed"), decision_index=inference_calls-1)
                                observation_records.append(snapshot)
                                row["policy_inference"] = snapshot
                                carrier_action = np.asarray(policy(observation[None]))
                                if budget is None:
                                    parameters = getattr(policy, "last_distribution", None)
                                    if parameters is None and callable(getattr(policy, "distribution", None)):
                                        mean, log_std = policy.distribution(observation[None])
                                        parameters = dict(bounded_latent_mean=mean, clipped_log_std=log_std)
                                        distribution_diagnostic_calls += 1
                                    if parameters is not None:
                                        mean, log_std = (np.asarray(parameters[k]) for k in ("bounded_latent_mean", "clipped_log_std"))
                                        if (mean.shape != (1, 26) or log_std.shape != (1, 26)
                                                or not np.isfinite(mean).all() or not np.isfinite(log_std).all()):
                                            raise ValueError("Invalid same-input target distribution parameters")
                                        snapshot.update(bounded_latent_mean=mean[0].copy(), clipped_log_std=log_std[0].copy(),
                                            distribution_input="same_actual_PRE_observation_as_action",
                                            learned_log_std=info.get("learned_log_std"),
                                            policy_sampling_std_scale=info.get("policy_sampling_std_scale", 1.))
                                if (carrier_action.shape != (1, 26) or not np.isfinite(carrier_action).all()
                                        or np.any(np.abs(carrier_action) > 1.) or np.any(carrier_action[:, active_actions:] != 0.)):
                                    raise ValueError("Invalid learned active-action/26-carrier ABI; no zero fallback")
                                action = carrier_action[0, :active_actions].copy()
                                snapshot.update(carrier_action=carrier_action[0].copy(), action_valid=True)
                            elif control == "random":
                                action = np.tanh(np.float32(random_std_scale) * random_rng.standard_normal(
                                    active_actions, dtype=np.float32)).astype(np.float32)
                            else:
                                action = np.zeros(active_actions)
                        previous_command = command
                        command = integrate_commands(command, action[:9], task, controller)
                        if staged and evidence.get("released", False):
                            limit = DT*np.array([.35, .015, .015])
                            command[4:7] = previous_command[4:7]+np.clip(
                                precision_targets(action, np)-previous_command[4:7], -limit, limit)
                        carrier = max(moving, 0)
                        mapper, options = posture.contact_task_requests, {}
                        if controller in (_brake_api().MODE, *_stance_api().MODES):
                            mapper = _stance_api().stance_requests if controller in _stance_api().MODES else _brake_api().brake_requests
                            if controller == _stance_api().REACH_MODE:
                                mapper = _stance_api().reach_requests
                            options = dict(root_position=pre.qpos[:3], root_rotation=np.asarray(pre.xmat[root_body]).reshape(3, 3), brake=action[9])
                        mapped = mapper(q0, qref[qi], command, carrier, hands, normals, feet, shoes,
                            arrays["target_positions"][0] if moving >= 0 else hands[0],
                            arrays["target_normals"][0] if moving >= 0 else normals[0], target_rotation,
                            model.jnt_range[joints], names, reference_tau_s=REFERENCE_TAU_S, action_scale=ACTION_SCALE, xp=np, **options)
                        if not mapped.valid:
                            raise ValueError("Cold FK nine-command mapper rejected geometry/ROM; not an infeasibility certificate")
                        previous_action = np.clip(np.r_[mapped.motor_requests, command[8]], -1., 1.)
                        knot = b.direct_motor_knot(model, qref, vref, np.r_[ACTION_SCALE * mapped.motor_requests, 0.], dt=DT)
                        qref, vref = np.asarray(knot.q_ref), np.asarray(knot.qd_ref)
                        separated_pre = evidence.get("released", False)
                        if capture_region is not None:
                            attached = manager.is_attached(capture_limb)
                            distance = sample["target_distance_m"]
                            row["capture_pre"] = dict(**manager._capture_measurement(
                                capture_limb, capture_region, pre, kinetic=False),
                                controller_distance_m=distance, grip=float(command[8]),
                                separated=separated_pre, attached=attached,
                                attempted=bool(command[8] > .5 and separated_pre and distance <= .001 and not attached))
                        changed = grip_lifecycle(manager, scene, task, command[8], separated_pre, sample["target_distance_m"])
                        if capture_region is not None and row["capture_pre"]["attempted"]:
                            row["capture_pre"]["accepted"] = changed
                            if changed:
                                row["capture_pre"]["initial_reaction_N"] = manager.capture_events[-1]["initial_reaction_N"]
                            else:
                                row["capture_pre"]["rejection"] = manager.last_capture_failure.get(capture_limb)
                        if changed:
                            pre = b.fresh_data(model, data)
                            sample = _measure(b, model, pre, scene, manager, active_task, groups)
                            if not support_valid(sample, required, active_task["source_contacts"]):
                                raise ValueError("Required support or global loaded foot contact/friction/slip invalid after grip change")
                    high = np.asarray(sample["support_valid"], bool).copy()
                    pending = scoring and 0 <= moving < 2 and command[8] < -.5
                    if pending:
                        high[moving] = False
                    key = (tuple(high), tuple(sample["active_hold_ids"]), int(np.sign(command[8])) if scoring else 0)
                    if key != cache_key or tick - allocation_tick >= ALLOCATION_PERIOD:
                        for name in ("low", "high"):
                            mask = high.copy()
                            if name == "low" and moving >= 0 and scoring:
                                mask[moving] = False
                            try:
                                options = dict(patch_center=True) if controller in _stance_api().MODES and scoring else {}
                                caches[name], plans[name] = _allocation(b, model, pre, scene, manager, sample, mask, np.concatenate((hands, feet)), **options)
                            except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
                                caches[name], plans[name] = None, dict(error=str(exc), infeasibility_certified=False)
                            allocations.append(dict(interval_index=tick, endpoint=name, valid=caches[name] is not None, plan=plans[name]))
                        allocation_tick, cache_key = tick, key
                    fraction = command[7] if scoring else 1.
                    if (fraction > 0 and caches["high"] is None) or (fraction < 1 and caches["low"] is None):
                        raise ValueError("Physical/control failure: support allocation unresolved, not an infeasibility certificate")
                    ff = (fraction * caches["high"] if fraction > 0 else np.zeros(25)) + ((1 - fraction) * caches["low"] if fraction < 1 else 0.)
                    if scoring:
                        # The GPU observation exposes allocation, not sole impedance.
                        policy_feedforward = np.asarray(ff).copy()
                        policy_plan_valid = np.array([caches[name] is not None for name in ("low", "high")])
                    if controller in _stance_api().MODES:
                        enabled = scoring and action[9] > .5
                        correction, sole = _stance_support_torque(b, model, pre, sample, feet, shoes, moving, enabled)
                        row.update(sole)
                        if enabled:
                            ff = ff+correction
                    if not scoring:
                        blend = min(tick * DT / .2, 1.)
                        blend = blend * blend * (3 - 2 * blend)
                        ff = (1 - blend) * preload + blend * ff
                    control_request = b.compute_pose_control(model, data, dict(zip(names, qref[qi])), kp=kp, kd=kd,
                        target_velocity=dict(zip(names, reference_velocity_scale * vref[vi])), feedforward=dict(zip(names, ff)))
                    row.update(pre_qpos=pre.qpos.copy(), pre_qvel=pre.qvel.copy(), commands=command.copy(), action=action.copy(),
                        reference=qref[qi].copy(), reference_rate=vref[vi].copy(), motor_feedforward_Nm=ff.copy(),
                        requested_torque_Nm=control_request.desired_Nm, motor_limits_Nm=limits.copy(), pre_goal=pre_goal,
                        ctrl=data.ctrl.copy(), eq_active=data.eq_active.copy())
                    b.mujoco.mj_step(model, data)
                    integrated += 1
                    row["integrated"] = True
                    torque = data.qfrc_actuator[vi].copy()
                    acceleration = (data.qvel[vi] - pre.qvel[vi]) / DT
                    jerk = (acceleration - previous_acceleration) / DT if previous_acceleration is not None else np.zeros(25)
                    previous_acceleration = acceleration
                    # Motor/state evidence survives a later contact-sensor failure.
                    row.update(actual_qpos=data.qpos.copy(), actual_qvel=data.qvel.copy(),
                        motor_applied_torque_Nm=torque, work_J=torque * (data.qpos[qi] - pre.qpos[qi]),
                        jerk_rad_s3=jerk, saturation=np.abs(control_request.desired_Nm) >= limits,
                        native_end_s=float(data.time))
                    if abs(data.time - before - DT) > 1e-12 or tuple(w.number for w in data.warning) != warnings:
                        raise ValueError("Native clock or numerical warning changed")
                    manager.completed_native_step(before, applied_data=data)
                    applied = _measure(b, model, data, scene, manager, active_task, groups)
                    # mj_step's qpos is already the endpoint, but its applied
                    # geometry is PRE. Bind future-END/root goals to saved PRE.
                    applied.update(pre_goal)
                    endpoint = b.fresh_data(model, data)
                    end = _measure(b, model, endpoint, scene, manager, active_task, groups)
                    end.update(target_evidence(endpoint, qref[qi]) if scoring else dict(
                        root_position=endpoint.qpos[:3].copy(), target_reference_feasible=False))
                    row.update(applied=applied, endpoint=end, endpoint_qpos=endpoint.qpos.copy(), endpoint_qvel=endpoint.qvel.copy())
                    if scoring and capture_region is not None:
                        row["capture_endpoint"] = manager._capture_measurement(capture_limb, capture_region, endpoint, kinetic=False)
                    if sole_observer is not None:
                        applied["sole_probe"] = sole_observer(model, data, applied)
                        end["sole_probe"] = sole_observer(model, endpoint, end)
                    if controller in _stance_api().MODES and tick % 10 == 0:
                        row["stance_diagnostics"] = _stance_diagnostics(b, model, endpoint, qref[qi], vref[vi],
                            mapped.target_reference if mapped is not None else qref[qi])
                        row["stance_diagnostics"]["applied_qacc"] = data.qacc.copy()
                    state = update_evidence(task if scoring else {k: v for k, v in prep_task.items() if k != "edge_probe"},
                        evidence if scoring else preparation,
                        applied, end, _stable(data.qvel) and _stable(endpoint.qvel))
                    state["selected_load_N"] = max(s["resultant_N"][moving] for s in (applied, end)) if moving >= 0 else 0.
                    if scoring:
                        if target_learned:
                            target_policy_state = policy_module.advance_observation_state(target_policy_state,
                                task, applied, end, state, layout.HOLD_ORDER)
                        evidence = state
                        if controller in (_brake_api().MODE, *_stance_api().MODES) and control == "positive":
                            positive_brake_ready = positive_brake_ready or bool(state["target_reference_feasible"]
                                and state["ready"] and state["source_window_s"] >= .5)
                    else:
                        preparation = state
                    row.update(state)
                    row.update(active_support_count=int(np.sum(end["support_valid"])),
                        applied_support_count=int(np.sum(applied["support_valid"])), forbidden=forbidden.copy())
                    if is_edge and scoring:
                        edge_ok = state["ready"] and all(s["edge"].get("static_qualified_sample", False) for s in (applied, end))
                        edge_ticks = edge_ticks + 1 if edge_ok else 0
                        row["edge_window_s"] = max(0, edge_ticks - 1) * DT
                    release_guard = manager.evaluate_and_update(applied_data=data)
                    if any(not d.maintain for d in release_guard.values()):
                        raise ValueError("Actual manager released an invalid/overloaded hand after integration")
                    if not state["valid"]:
                        raise ValueError("Required support or global loaded foot contact/friction/slip invalid at applied or endpoint sample")
                    for measured in (data, endpoint):
                        error = b._static_source_error(model, measured)
                        b.validate_reference_pose(model, measured.qpos)
                        if error or np.any(measured.qfrc_applied) or np.any(measured.xfrc_applied):
                            raise ValueError(error or "Undeclared actual external wrench")
                    if np.any(np.abs(torque) > limits + 1e-8) or np.any(data.qfrc_actuator[:6]):
                        raise ValueError("Actual motor gear force or unactuated-root authority violation")
                    for s in (applied, end):
                        if forbidden_recontact(s, forbidden):
                            raise ValueError("Forbidden per-limb source recontact")
                    if scoring and state["released_now"]:
                        forbidden[moving, source_ids[moving]] = True
                    if scoring and task["context"].get("completion_mode") == "event" and state["task_qualified"]:
                        status = "TASK_SUCCESS"
                except (ValueError, FloatingPointError, np.linalg.LinAlgError, b.AttachmentStateError) as exc:
                    status, reason = "PHYSICAL_FAILURE", str(exc)
                    row["stop_reason"] = reason
                    if controller in _stance_api().MODES:
                        row["stance_diagnostics"] = dict(applied_qacc=data.qacc.copy(),
                            applied_qfrc_bias=data.qfrc_bias.copy(), applied_qfrc_passive=data.qfrc_passive.copy(),
                            applied_qfrc_constraint=data.qfrc_constraint.copy())
                        try:
                            endpoint = b.fresh_data(model, data)
                            row["stance_diagnostics"].update(_stance_diagnostics(b, model, endpoint, qref[qi], vref[vi],
                                mapped.target_reference if mapped is not None else qref[qi]))
                        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as diagnostic_error:
                            row["stance_diagnostic_error"] = str(diagnostic_error)
                    if row["integrated"] and "endpoint" not in row:
                        try:
                            manager.evaluate_and_update(applied_data=data)
                        except (ValueError, FloatingPointError, b.AttachmentStateError) as guard_error:
                            row["grasp_guard_error"] = str(guard_error)
                if row["integrated"]:
                    records.append(row if budget is not None else {k: row[k] for k in
                        ("phase", "motor_applied_torque_Nm", "work_J", "jerk_rad_s3", "saturation",
                         "active_support_count", "applied_support_count") if k in row})
                logged = row
                if budget is None:
                    row["visual_state_sample"] = bool(tick % 10 == 0 or status != "RUNNING"
                        or tick + 1 == PREPARATION_INTERVALS + round(horizon / DT))
                    if not row["visual_state_sample"]:
                        logged = _compact_sample(row)
                stream.write(json.dumps(_json(logged), allow_nan=False,
                    separators=(",", ":") if budget is None else None) + "\n")
                if status != "RUNNING":
                    break
            else:
                status = "HORIZON"
    if budget is not None:
        budget.check()
    actual_intervals = budget.actual["native_intervals"] if budget is not None else integrated
    if status in ("HORIZON", "TASK_SUCCESS") and actual_intervals != integrated:
        status, reason = "PHYSICAL_FAILURE", "Native integration count differs from the authoritative guard counter"
    qualified = bool((status == "HORIZON" or status == "TASK_SUCCESS" and task["context"].get("completion_mode") == "event")
        and evidence.get("task_qualified", False)
        and (not is_edge or max(0, edge_ticks - 1) * DT >= .5))
    measured = [r for r in records if "motor_applied_torque_Nm" in r]
    quality = {}
    group_masks = dict(arm=np.array([any(k in n for k in ("shoulder", "elbow", "wrist")) for n in names]),
        leg=np.array([any(k in n for k in ("hip", "knee", "ankle")) for n in names]),
        waist=np.array([n.startswith("waist") for n in names]), all=np.ones(25, bool))
    for phase in ("prepare", "unloaded", "released", "landed", "stable", "unknown", "all"):
        rows = [r for r in measured if phase == "all" or r.get("phase", "unknown") == phase]
        tau = np.asarray([r["motor_applied_torque_Nm"] for r in rows]).reshape(-1, 25)
        quality[phase] = dict(intervals=len(rows), duration_s=len(rows) * DT,
            torque_squared_Nm2_s=DT * (tau * tau).sum(axis=0), peak_torque_Nm=np.max(np.abs(tau), axis=0, initial=0.),
            absolute_work_J=sum(float(np.abs(r["work_J"]).sum()) for r in rows),
            jerk_squared_rad2_s5=DT * sum(float(np.square(r["jerk_rad_s3"]).sum()) for r in rows),
            saturation_s=DT * np.sum([r["saturation"] for r in rows], axis=0) if rows else np.zeros(25))
        quality[phase]["group_effort"] = {group: dict(
            absolute_torque_integral_Nm_s=float(DT * np.abs(tau[:, mask]).sum()),
            normalized_torque_squared_integral_s=float(DT * np.square(tau[:, mask] / limits[mask]).sum()),
            absolute_work_J=sum(float(np.abs(r["work_J"][mask]).sum()) for r in rows))
            for group, mask in group_masks.items()}
    report = dict(complete=True, status=status, stop_reason=reason or ("task_not_met_at_horizon" if not qualified else ""),
        physical_valid=status in ("HORIZON", "TASK_SUCCESS"), task_success=qualified, success=qualified,
        task_id=bound["task_id"], task=task, candidate=candidate, start_id=pose["id"],
        control=control, inference_label="frozen_reach20_numpy_closed_loop" if target_learned and controller == _stance_api().REACH_MODE else
            "frozen_target10_numpy_closed_loop" if target_learned else
            "frozen_new636_numpy_closed_loop" if learned else
            "independent_positive_reference" if control == "positive" else
            "independent_zero_mean_numpy_random" if control == "random" else "zero_reference",
        learned_inference=bool(inference_calls), policy_inference_calls=inference_calls,
        policy_decisions=decisions, episodes=1,
        integrated_intervals=integrated, native_intervals=actual_intervals,
        horizon_s=float(horizon), actual_task_duration_s=max(0, integrated - PREPARATION_INTERVALS) * DT,
        backend_conformance="not_claimed; cross_backend_task_comparisons_require_identical_horizons",
        contact_policy=dict(version="contact_task_native_strict_v2",
            native=dict(loaded_foot_force_cutoff_N=FORCE_TOLERANCE, friction_tolerance_N=FORCE_TOLERANCE,
                friction_rule="Ft <= mu*Fn + tolerance_N; real FootSupportSensor admissibility",
                edge_friction_utilization_tolerance=1e-6, loaded_contact_scope="all_feet_including_selected_unrequired"),
            gpu=dict(loaded_foot_force_cutoff_N=1e-4, friction_tolerance_N=1e-4),
            identical_contact_epsilons=False,
            matched_success_requires="independent_native_and_gpu_success_at_identical_horizons"),
        source_preparation_intervals=min(integrated, PREPARATION_INTERVALS),
        task_intervals=max(0, integrated - PREPARATION_INTERVALS), source_preparation=preparation, evidence=evidence,
        cold_qpos=q0, matched_source_scope="identical_cold_qpos_not_identical_settled_state_dynamics",
        active_support_counts=dict(three=sum(r.get("active_support_count") == 3 for r in records),
            unknown=max(0, actual_intervals - sum("active_support_count" in r for r in records)),
            applied_three=sum(r.get("applied_support_count") == 3 for r in records),
            applied_unknown=max(0, actual_intervals - sum("applied_support_count" in r for r in records)),
            denominator="authoritative_native_guard_counter_including_unmeasured_exposure" if budget is not None
                else "local_direct_mj_step_counter_including_unmeasured_exposure"),
        controller=dict(action_scale=.25, effective_rate_rad_s=.125, rate_limit_rad_s=.5,
            acceleration_limit_rad_s2=2., gain_scale=1., reference_tau_s=1.5, allocation_period_intervals=50,
            reference_velocity_scale=reference_velocity_scale,
            writes_root_data=False, injects_reactions=False,
            target_reference_scope="full_END_geometry_ROM_at_actual_PRE_and_endpoint_root_SO3_not_path_or_landing"), quality=quality,
        geometry_id=bound["context"]["geometry_id"], model_sha256=bank["model_xml_sha256"],
        physical_signature_sha256=physical_signature,
        profile_sha256=bank["fixture_metadata"]["profile_sha256"],
        edge_probe=bank.get("edge_probe"), edge_window_s=max(0, edge_ticks - 1) * DT,
        edge_qualified=bool(is_edge and qualified), allocations=allocations,
        actual_counters=deepcopy(budget.actual) if budget is not None else dict(episodes=1,
            native_intervals=integrated, policy_decisions=decisions, actor_calls=inference_calls,
            training_transitions=0, evaluation_transitions=math.ceil(max(0, integrated - PREPARATION_INTERVALS) / DECISION_INTERVALS),
            optimizer_updates=0))
    if controller in (_brake_api().MODE, *_stance_api().MODES):
        extension = _stance_api() if controller in _stance_api().MODES else _brake_api()
        options = dict(mode=controller) if controller in _stance_api().MODES else {}
        report["controller"] = extension.controller_contract(report["controller"], **options)
        if staged:
            report["controller"]["endpoint_targets"] = staged_descriptor()
        report["positive_brake_ready"] = positive_brake_ready
    if controller in _stance_api().MODES and status == "PHYSICAL_FAILURE":
        report["last_fault"] = row
    if learned:
        report.update(policy_source=info.get("source_checkpoint"),
            policy_target_qualification=info.get("target_qualification"),
            policy_observations=observation_records,
            policy_observation_label="actual_current_physical_PRE_observation636_not_replay",
            policy_statistics="frozen_no_adaptation", policy_period_s=DT * DECISION_INTERVALS,
            policy_preparation_inference_calls=0, learned_diagnostic=not target_learned,
            backend_conformance="not_claimed; requires_actual_matched_Native_and_GPU_runs_current_source_epoch")
        if target_learned:
            report.update(policy_abi=info.get("abi", policy_module.ABI), policy_export_job=c.get("trace_job"),
                policy_sampling=c.get("policy_sampling", "mean"), policy_sampling_seed=c.get("policy_sampling_seed"),
                policy_rng=info.get("native_rng"),
                policy_distribution=info.get("distribution"), stats_adaptation=False, optimizer_updates=0)
    if budget is None:
        report.update(execution="local_supervisor_free", policy_info=info,
            integration_counter="local_direct_mj_step", actor_calls=inference_calls,
            training_transitions=0, evaluation_transitions=report["actual_counters"]["evaluation_transitions"],
            runtime_s=runtime_s, elapsed_s=time.monotonic() - started,
            visual_state_period_s=.02, raw_metrics_period_s=DT, all_failed_episodes_retained=True,
            distribution_diagnostic_calls=distribution_diagnostic_calls,
            physical_signature_scope="model_profile_controller_clocks_without_source_epoch_admission",
            transition_semantics="task_decision_windows_with_integrated_exposure_including_terminal_partial_windows",
            backend_conformance="not_claimed; requires_actual_matched_Native_and_GPU_runs_at_identical_horizons",
            action_channels=dict(selected_support=7, selected_hand_grip=8),
            terminal_state=dict(native_s=float(data.time), qpos=data.qpos.copy(), qvel=data.qvel.copy(),
                ctrl=data.ctrl.copy(), eq_active=data.eq_active.copy()))
        if control == "random":
            report["random_control"] = dict(seed=seed, std_scale=random_std_scale, latent_mean="exact_zero",
                learned_feedback=False, rng="numpy_PCG64_standard_normal_float32",
                action="tanh(std_scale*standard_normal)", active_actions=active_actions, carrier_size=26)
    if effective_options is not None:
        adopted = "contact_adoption" in bank or "contact_adoption" in bank.get("edge_source_bank", {})
        report.update(effective_options=effective_options, diagnostic_only=not adopted,
            physical_scope="contact_physical" if adopted else "contact_diagnostic_only",
            training_gate=False, full_task_qualified=False,
            contact_impratio=effective_options["native_impratio"])
    if controller == _stance_api().REACH_MODE:
        report.update(task_horizon_s=20., task_budget_contract="contact_task_reach20_v1")
    _write(output / "qualification.json", report)
    return _json(report)
