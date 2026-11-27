#!/usr/bin/env python3
"""CPU-only Native contact diagnostic for an isolated Track A shoe and foot ledge.

The rig supplies reaction moments (fixed attitude) but cannot support a force
along any translation axis. This is not whole-body, ankle-torque, or route
qualification. Writes one JSON report to stdout; exit 1 if a guard fails.
"""

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
from itertools import product
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from boulder_v1.natural_stance import make_fixture
from boulder_v1.support import FORCE_TOLERANCE, MAX_SLIP_SPEED, MIN_NORMAL_ALIGNMENT


CASES = ("flat", "toe_down", "inside", "outside")
CORNERS = np.array(list(product((-1, 1), repeat=3)))
REFLECT_X = np.array([-1., 1., 1.])
GAP = .0005
DEPTH_LIMIT = .005
WINDOW = .5
LOAD_START = .4


def trial_rig(source, source_data, xml, side, case, degrees):
    shoe_name, ledge_name = f"{side}_foot_geom", f"geom_{side}_foot"
    shoe, ledge = source.geom(shoe_name), source.geom(ledge_name)
    tread = source_data.geom_xmat[ledge.id].reshape(3, 3).copy()
    top = source_data.geom_xpos[ledge.id] + tread[:, 2] * ledge.size[2]
    medial = 1 if side == "left" else -1
    tilt_axis, signed_angle, band = {
        "flat": (0, 0., None),
        "toe_down": (0, -degrees, np.array([0., 1., 0.])),
        "inside": (1, medial * degrees, np.array([medial, 0., 0.])),
        "outside": (1, -medial * degrees, np.array([-medial, 0., 0.])),
    }[case]
    quat = np.zeros(4)
    angle = np.deg2rad(signed_angle) / 2
    quat[0], quat[tilt_axis + 1] = np.cos(angle), np.sin(angle)
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat)
    rotation = tread @ matrix.reshape(3, 3)
    # Same in-plane shoe center as the source fixture's nominal FK. Lift to
    # a known positive gap at the lowest corner, not authored penetration.
    center = source_data.geom_xpos[shoe.id].copy()
    normal = tread[:, 2]
    low = min(((CORNERS * shoe.size) @ rotation.T + center - top) @ normal)
    center += (GAP - low) * normal
    mujoco.mju_mat2Quat(quat, rotation.ravel())

    root = ET.Element("mujoco", model="track_a_isolated_edging")
    for name in ("compiler", "option", "default"):
        root.append(deepcopy(xml.find(name)))
    world = ET.SubElement(root, "worldbody")
    world.append(deepcopy(xml.find("./worldbody/geom[@name='floor']")))
    for name in ("resting_wall", f"contact_{side}_foot"):
        world.append(deepcopy(xml.find(f"./worldbody/body[@name='{name}']")))
    shoe_body = ET.SubElement(world, "body", name=f"{side}_foot",
                             pos=" ".join(map(str, center - rotation @ shoe.pos)),
                             quat=" ".join(map(str, quat)))
    for i in range(3):
        axis = np.eye(3)[i]
        ET.SubElement(shoe_body, "joint", name=f"slide_{i}", type="slide",
                      axis=" ".join(map(str, axis)), limited="false", armature="0", damping="0")
    shoe_body.append(deepcopy(xml.find(f".//geom[@name='{shoe_name}']")))
    pairs = ET.SubElement(root, "contact")
    for surface in (ledge_name, "resting_wall_geom", "floor"):
        pairs.append(deepcopy(xml.find(f"./contact/pair[@geom1='{shoe_name}'][@geom2='{surface}']")))
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    ids = tuple(model.geom(name).id for name in (shoe_name, ledge_name))
    for name in (shoe_name, ledge_name):
        for attr in ("size", "pos", "quat", "friction", "solref", "solimp", "margin", "gap",
                     "type", "contype", "conaffinity", "condim"):
            np.testing.assert_array_equal(getattr(model.geom(name), attr), getattr(source.geom(name), attr))
    for node in pairs:
        surface = node.get("geom2")
        src_ids = {shoe.id, source.geom(surface).id}
        dst_ids = {ids[0], model.geom(surface).id}
        i, = [i for i, pair in enumerate(zip(source.pair_geom1, source.pair_geom2)) if set(pair) == src_ids]
        j, = [j for j, pair in enumerate(zip(model.pair_geom1, model.pair_geom2)) if set(pair) == dst_ids]
        for attr in ("dim", "friction", "solref", "solreffriction", "solimp", "margin", "gap"):
            field = f"pair_{attr}"
            np.testing.assert_array_equal(getattr(model, field)[j], getattr(source, field)[i])
    np.testing.assert_array_equal(model.body_mass[model.geom_bodyid[ids[0]]], source.body_mass[shoe.bodyid[0]])
    if ((model.nq, model.nv, model.neq, model.nu) != (3, 3, 0, 0)
            or np.any(model.jnt_limited) or np.any(model.dof_damping) or np.any(model.dof_frictionloss)
            or not np.array_equal(model.jnt_axis, np.eye(3))):
        raise ValueError("The rig must have three free translations, no passive damping, motors or equalities")
    if not mujoco.mj_isPyramidal(model):
        raise ValueError("Expected the Track A pyramidal friction cone")
    return model, ids, tread, top, band, signed_angle


def measure(model, data, ids, tread, top, band):
    shoe, ledge = ids
    shoe_body, ledge_body = model.geom_bodyid[list(ids)]
    center = data.geom_xpos[shoe]
    rotation = data.geom_xmat[shoe].reshape(3, 3)
    size = model.geom_size[shoe]
    normal = tread[:, 2]
    corners = (CORNERS * size) @ rotation.T + center
    distances = (corners - top) @ normal
    wall_y = data.geom("resting_wall_geom").xpos[1] - model.geom("resting_wall_geom").size[1]
    expected_pair = set(ids)
    contacts, unexpected = [], set()
    total = np.zeros(3)
    for index, contact in enumerate(data.contact):
        if {contact.geom1, contact.geom2} != expected_pair:
            unexpected.add(tuple(model.geom(g).name for g in (contact.geom1, contact.geom2)))
            continue
        frame = contact.frame.reshape(3, 3)
        sign = 1 if contact.geom2 == shoe else -1
        n = sign * frame[0]
        wrench = np.zeros(6)
        mujoco.mj_contactForce(model, data, index, wrench)
        fn, ft = float(wrench[0]), float(np.linalg.norm(wrench[1:3]))
        force = sign * frame.T @ wrench[:3]
        total += force
        jp, js = np.zeros((2, 3, model.nv))
        mujoco.mj_jac(model, data, jp, None, contact.pos, shoe_body)
        mujoco.mj_jac(model, data, js, None, contact.pos, ledge_body)
        relative = (jp - js) @ data.qvel
        slip = relative - n * (n @ relative)
        local = (contact.pos - center) @ rotation
        mu = contact.friction[:2]
        pyramid = float(np.sum(np.abs(wrench[1:3]) / mu))
        contacts.append(dict(point_world_m=contact.pos.tolist(), point_shoe_m=local.tolist(),
            point_normalized_shoe=(local / size).tolist(), normal_world_on_shoe=n.tolist(),
            force_world_on_shoe_N=force.tolist(), force_shoe_N=(rotation.T @ force).tolist(),
            normal_force_N=fn, tangential_force_N=ft, slip_world_m_s=slip.tolist(),
            slip_m_s=float(np.linalg.norm(slip)), friction=contact.friction.tolist(),
            friction_utilization=ft / (min(mu) * fn) if fn > FORCE_TOLERANCE else None,
            pyramid_utilization=pyramid / fn if fn > FORCE_TOLERANCE else None,
            pyramid_excess_N=pyramid - fn, condim=int(contact.dim),
            solver_active=bool(contact.efc_address >= 0), separation_m=float(contact.dist),
            sole_alignment=float(rotation[:, 2] @ n), tread_alignment=float(normal @ n)))
    loaded = [p for p in contacts if p["normal_force_N"] > FORCE_TOLERANCE]
    distinct = []
    for p in loaded:
        point = np.array(p["point_world_m"])
        if all(np.linalg.norm(point - q) >= .001 for q in distinct):
            distinct.append(point)
    bottom = [p for p in loaded if p["point_normalized_shoe"][2] <= -.8]
    load = sum(p["normal_force_N"] for p in bottom)
    centroid = np.average([p["point_normalized_shoe"] for p in bottom], axis=0,
                          weights=[p["normal_force_N"] for p in bottom]) if load else None
    fraction, signed_centroid = None, None
    if band is not None and centroid is not None:
        fraction = float(sum(p["normal_force_N"] for p in bottom
                             if band @ p["point_normalized_shoe"] >= .6) / load)
        signed_centroid = float(band @ centroid)

    # The translational fixture must have no hidden supporting force. Check
    # Newton's law at the same epoch as the collision solve, not across a step.
    jp = np.zeros((3, model.nv))
    mujoco.mj_jacBodyCom(model, data, jp, None, shoe_body)
    mass = model.body_mass[shoe_body]
    net_applied = data.xfrc_applied[shoe_body, :3] + mass * model.opt.gravity
    closure = np.linalg.norm(total + net_applied - mass * (jp @ data.qacc))
    return dict(time_s=float(data.time), center_world_m=center.tolist(),
                shoe_plus_z_world=rotation[:, 2].tolist(), plane_alignment=float(rotation[:, 2] @ normal),
                contacts=contacts, loaded_points=len(loaded), distinct_loaded_points=len(distinct),
                bottom_load_N=load, bottom_centroid_normalized_shoe=None if centroid is None else centroid.tolist(),
                target_band_fraction=fraction, target_signed_centroid=signed_centroid,
                tread_normal_load_N=float(total @ normal), total_force_world_N=total.tolist(),
                total_force_shoe_N=(rotation.T @ total).tolist(), net_applied_world_N=net_applied.tolist(),
                max_loaded_slip_m_s=max((p["slip_m_s"] for p in loaded), default=None),
                max_loaded_friction_utilization=max((p["friction_utilization"] for p in loaded), default=None),
                max_loaded_pyramid_utilization=max((p["pyramid_utilization"] for p in loaded), default=None),
                minimum_sole_plane_gap_m=float(min(distances)), wall_clearance_m=float(wall_y - max(corners[:, 1])),
                floor_clearance_m=float(min(corners[:, 2])), unexpected_pairs=sorted(unexpected),
                translation_force_closure_error_N=float(closure))


def run_trial(model, ids, tread, top, band, side, case, signed_angle, target, shear, *, controls):
    data, scratch = mujoco.MjData(model), mujoco.MjData(model)
    body = model.geom_bodyid[ids[0]]
    mu = float(model.geom_friction[ids[1], 0])
    dt = model.opt.timestep
    mass = model.body_mass[body]
    warnings = [0] * len(data.warning)

    def snapshot(live):
        mujoco.mj_copyData(scratch, model, live)
        mujoco.mj_forward(model, scratch)
        arrays = (scratch.qpos, scratch.qvel, scratch.qacc, scratch.efc_force, scratch.geom_xpos)
        if not all(np.isfinite(a).all() for a in arrays):
            raise ValueError(f"Nonfinite native state: {side}/{case}, t={live.time}")
        for i, (a, b) in enumerate(zip(live.warning, scratch.warning)):
            warnings[i] = max(warnings[i], a.number, b.number)
        return measure(model, scratch, ids, tread, top, band)

    def step(live, desired):
        # Remove only the already-accounted-for gravity from the prescribed net
        # wrench. At the COM we apply force, not a position or velocity command.
        live.xfrc_applied[body, :3] = desired - mass * model.opt.gravity
        mujoco.mj_step(model, live)
        return snapshot(live)

    cold = snapshot(data)
    static = dict(native_steps=0, geometric_alignment_pass=cold["plane_alignment"] >= MIN_NORMAL_ALIGNMENT,
                  measured=cold)
    demand = target * np.array([shear[0], shear[1], -1.])
    steps, window_steps = round((LOAD_START + WINDOW) / dt), round(WINDOW / dt)
    rows = [step(data, tread @ (demand * min(1., (i + 1) * dt / .2))) for i in range(steps)]
    window = rows[-window_steps:]

    def collision_guards(row):
        # MuJoCo may clamp the unused friction slots to mjMINMU. With condim=3
        # they cannot generate torsion or rolling resistance.
        return dict(clear_of_wall_and_floor=not row["unexpected_pairs"]
                    and min(row["wall_clearance_m"], row["floor_clearance_m"]) > 0,
                    force_closure=row["translation_force_closure_error_N"] <= 1e-6,
                    unilateral_friction=all(p["condim"] == 3 and all(abs(x - mu) < 1e-12 for x in p["friction"][:2])
                        and p["normal_force_N"] >= -FORCE_TOLERANCE and p["pyramid_excess_N"] <= 1e-6
                        for p in row["contacts"]),
                    bounded_contact_depth=all(p["separation_m"] >= -DEPTH_LIMIT for p in row["contacts"]))

    def guard_failures(samples):
        first = {}
        for row in samples:
            for name, ok in collision_guards(row).items():
                if not ok:
                    first.setdefault(name, row["time_s"])
        return first

    collisions = guard_failures([cold, *rows])
    checks = dict(cold_clearance=abs(cold["minimum_sole_plane_gap_m"] - GAP) < 1e-10 and not cold["contacts"],
                  collision_only=not collisions,
                  complete_clock=abs(data.time - steps * dt) < 1e-10,
                  sustained_normal_load=all(.95 * target <= r["tread_normal_load_N"] <= 1.05 * target for r in window),
                  multiple_loaded_points=all(r["distinct_loaded_points"] >= 2 for r in window),
                  bottom_load=all(r["bottom_load_N"] >= .90 * target for r in window),
                  supported_by_tread=all(p["tread_alignment"] >= MIN_NORMAL_ALIGNMENT and p["solver_active"]
                      for r in window for p in r["contacts"] if p["normal_force_N"] > FORCE_TOLERANCE),
                  low_slip=all(r["max_loaded_slip_m_s"] is not None and r["max_loaded_slip_m_s"] <= MAX_SLIP_SPEED
                               for r in window))
    if band is not None:
        checks["target_band_loaded"] = all(r["target_band_fraction"] is not None and r["target_band_fraction"] >= .70
                                           and r["target_signed_centroid"] >= .50 for r in window)
    controls_report = {}
    if controls:
        # Branch from the same settled physical state. Do not reset its velocity
        # or position. Keep normal load for a shear overload, then separately
        # reverse the normal load to check separation without tensile support.
        for label, desired, duration in (
            ("shear_overload", [1.2 * mu * target, 0., -target], .04),
            ("pull_off", [0., 0., .2 * target], .06),
        ):
            branch = mujoco.MjData(model)
            mujoco.mj_copyData(branch, model, data)
            samples = [step(branch, tread @ desired) for _ in range(round(duration / dt))]
            final = samples[-1]
            evidence = {}
            if label == "shear_overload":
                slipping = [r for r in samples if r["bottom_load_N"] >= .90 * target
                            and r["max_loaded_slip_m_s"] > MAX_SLIP_SPEED
                            and r["max_loaded_pyramid_utilization"] >= .95]
                passed = len(slipping) >= 3
                evidence = dict(loaded_slipping_endpoints=len(slipping),
                                peak_loaded_slip=max(slipping, key=lambda r: r["max_loaded_slip_m_s"], default=None))
            else:
                passed = all(r["minimum_sole_plane_gap_m"] > GAP and not r["contacts"] for r in samples[-5:])
            failures = guard_failures(samples)
            checks[label] = bool(passed and not failures)
            controls_report[label] = dict(native_steps=len(samples), applied_net_load_tread_N=desired,
                                          passed=checks[label], first_collision_guard_failure_s=failures,
                                          final=final, **evidence)
    checks["no_native_warnings"] = not any(warnings)

    def span(key):
        values = [r[key] for r in window if r[key] is not None]
        return [min(values), max(values)] if values else None

    summary = {key: span(key) for key in ("tread_normal_load_N", "bottom_load_N", "distinct_loaded_points",
               "target_band_fraction", "target_signed_centroid", "max_loaded_slip_m_s",
               "max_loaded_friction_utilization", "max_loaded_pyramid_utilization",
               "minimum_sole_plane_gap_m", "wall_clearance_m", "translation_force_closure_error_N")}
    peak_slip = max(window, key=lambda r: r["max_loaded_slip_m_s"] or 0.)
    return dict(side=side, case=case, signed_tilt_deg=signed_angle, checks=checks, passed=all(checks.values()),
                warnings=warnings, native_steps=steps, dt_s=float(dt), window_s=window_steps * dt,
                first_collision_guard_failure_s=collisions,
                static_alignment_comparator=static, window_ranges=summary,
                loaded_point_count_histogram=dict(Counter(r["distinct_loaded_points"] for r in window)),
                final=window[-1], peak_slip=peak_slip, controls=controls_report)


def compare_mirror(left, right):
    l, r = left["final"], right["final"]
    force_error = float(np.linalg.norm(l["total_force_shoe_N"] - REFLECT_X * r["total_force_shoe_N"]))
    centroid_error = None
    if l["bottom_centroid_normalized_shoe"] is not None and r["bottom_centroid_normalized_shoe"] is not None:
        centroid_error = float(np.linalg.norm(l["bottom_centroid_normalized_shoe"]
                                             - REFLECT_X * r["bottom_centroid_normalized_shoe"]))
    key = "max_loaded_slip_m_s"
    l_range, r_range = left["window_ranges"][key], right["window_ranges"][key]
    slip_error = abs(l_range[1] - r_range[1]) if l_range and r_range else None
    return dict(passed=bool(force_error <= 1. and centroid_error is not None and centroid_error <= .10
                            and slip_error is not None and slip_error <= .002),
                final_shoe_force_error_N=force_error, final_normalized_centroid_error=centroid_error,
                peak_slip_error_m_s=slip_error)


def run(degrees, shear_fraction):
    source, seed_data, scene, _, seed, meta = make_fixture("symmetric_slope15")
    seed_data.qpos[:] = seed
    mujoco.mj_kinematics(source, seed_data)
    xml = ET.fromstring(meta["mjcf_xml"])
    weight = float(source.body_subtreemass[source.body("climber_root").id] * np.linalg.norm(source.opt.gravity))
    target = .15 * weight
    shear = {side: [sign * .6 * shear_fraction, -.8 * shear_fraction]
             for side, sign in (("left", 1), ("right", -1))}
    trials, geometry = {}, {}
    for side in ("left", "right"):
        trials[side] = {}
        for case in CASES:
            model, ids, tread, top, band, angle = trial_rig(source, seed_data, xml, side, case, degrees)
            trials[side][case] = run_trial(model, ids, tread, top, band, side, case, angle, target, shear[side],
                                           controls=(side, case) == ("left", "toe_down"))
        shoe, ledge = (source.geom(name) for name in (f"{side}_foot_geom", f"geom_{side}_foot"))
        geometry[side] = dict(shoe=shoe.name, shoe_half_size_m=shoe.size.tolist(), shoe_body_offset_m=shoe.pos.tolist(),
                              shoe_mass_kg=float(source.body_mass[shoe.bodyid[0]]), ledge=ledge.name,
                              ledge_half_size_m=ledge.size.tolist(), ledge_center_world_m=scene.region(f"{side}_foot").position,
                              ledge_rotation_world=tread.tolist(), ledge_slope_deg=meta["tread_slope_deg"],
                              shoe_geom_friction=shoe.friction.tolist(), ledge_geom_friction=ledge.friction.tolist())
    mirror = {case: compare_mirror(trials["left"][case], trials["right"][case]) for case in CASES}
    return dict(schema="unified_edging_probe_v1", backend="MuJoCo Native CPU", mujoco_version=mujoco.__version__,
                scope="Shoe-only controlled rig; fixed attitude can supply reaction moments. No whole-body, "
                      "ankle/leg actuation, balance, or route qualification. No adhesion, pose writes during integration, "
                      "translation servo, motors, equality constraints, or tangential damping outside contact.",
                whole_body_qualified=False, source_fixture=meta["fixture"],
                source_xml_sha256=hashlib.sha256(meta["mjcf_xml"].encode()).hexdigest(), geometry=geometry,
                attitude_deg_from_tread=degrees, full_body_reference_weight_N=weight, target_tread_normal_load_N=target,
                target_shear_magnitude_over_normal=shear_fraction, target_shear_fractions_tread_xy=shear,
                sample_epoch="Fresh Native forward solve at each completed mj_step endpoint, on a copy of live data",
                comparator="Unloaded t=0 plane alignment dot product vs legacy .90 threshold; flat is also "
                           "integrated on each side at matched load. Alignment alone is not support evidence.",
                guard_limits=dict(alignment_dot_min=MIN_NORMAL_ALIGNMENT, slip_m_s_max=MAX_SLIP_SPEED,
                                  contact_penetration_m_max=DEPTH_LIMIT, distinct_point_spacing_m_min=.001,
                                  target_band_normalized_cutoff=.6, target_band_load_fraction_min=.70,
                                  target_signed_centroid_min=.50, mirror_force_N_max=1., mirror_centroid_max=.10,
                                  mirror_peak_slip_m_s_max=.002),
                trials=trials, mirror=mirror,
                rig_feasible=all(r["passed"] for cases in trials.values() for r in cases.values())
                             and all(r["passed"] for r in mirror.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--degrees", type=int, choices=(3, 5, 8), default=8,
                        help="Tilt relative to tread, not world horizontal (default: 8)")
    parser.add_argument("--shear-fraction", type=float, choices=(.20, .25), default=.20,
                        help="Tangential load magnitude divided by normal load (default: 0.20)")
    args = parser.parse_args()
    try:
        report = run(args.degrees, args.shear_fraction)
        serialized = json.dumps(report, indent=2, allow_nan=False)
    except (AssertionError, FloatingPointError, ValueError) as exc:
        report = dict(schema="unified_edging_probe_v1", rig_feasible=False, whole_body_qualified=False,
                      error=f"{type(exc).__name__}: {exc}")
        serialized = json.dumps(report, indent=2, allow_nan=False)
    print(serialized)
    return 0 if report["rig_feasible"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
