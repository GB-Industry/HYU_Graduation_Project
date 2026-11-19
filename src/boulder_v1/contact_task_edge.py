"""Static H8 shoe-roll probes and pure measured edge predicates.

An authored pose is neither an edge layout nor a qualified physical trajectory.
Only the lazy backend below can solve/admit a pose; import is NumPy-only.
"""
from copy import deepcopy
import hashlib
import math
from types import SimpleNamespace

import numpy as np

from . import contact_task_layout as layout
from .contact_geometry import Frame
from .contact_task import _digest
from .schema import Limb

END_FROM_GEOM = np.array([0., .055, -.007])


def probe_spec(limb, side, roll_deg=5):
    if (limb not in ("LEFT_FOOT", "RIGHT_FOOT") or side not in ("medial", "lateral")
            or type(roll_deg) is not int or roll_deg not in (3, 5, 8)):
        raise ValueError("Require one full foot limb, medial/lateral and explicit 3/5/8 degree roll")
    return dict(limb=limb, side=side, roll_deg=roll_deg, minimum_load_N=.15 * 78.3 * 9.81,
        minimum_load_BW=.15, side_fraction_min=.70, signed_centroid_min=.50, stable_window_s=.5)


def edge_frame(center, rotation, limb, side, roll_deg=5):
    """Rotate cold shoe R@Ry(theta), retaining its old bottom, no added compression.

    END is relative to the actual geom center, not the ankle or toe yaw frame.
    The cold sole's existing compression is retained, never increased.
    """
    probe_spec(limb, side, roll_deg)
    center, rotation = np.asarray(center, float), np.asarray(rotation, float)
    if (center.shape != (3,) or rotation.shape != (3, 3) or not np.isfinite(center).all()
            or not np.isfinite(rotation).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8, rtol=0)
            or not np.isclose(np.linalg.det(rotation), 1., atol=1e-8, rtol=0)):
        raise ValueError("Require finite cold shoe center and SO(3)")
    sign = (1 if limb == "LEFT_FOOT" else -1) * (1 if side == "medial" else -1)
    theta = sign * math.radians(roll_deg)
    c, s = math.cos(theta), math.sin(theta)
    rolled = rotation @ np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])
    height = .04 * abs(s) + .018 * c
    desired_center = center + rotation[:, 2] * (height - .018)
    end = desired_center + rolled @ END_FROM_GEOM
    return Frame(tuple(end), tuple(map(tuple, rolled)))


def edge_measurement(points_world, normal_loads, center, rotation, half_size, probe, *,
                     body_weight_N, support_valid, friction_valid, slip_m_s, stable):
    """Normal-weighted shoe-local sole evidence. Yaw is diagnostic only.

    Fractions use the signed outer band x >= .6; z == -.8 is admitted.
    A positive signed centroid always means the declared physical edge side.
    """
    expected = probe_spec(probe["limb"], probe["side"], probe["roll_deg"])
    if any(probe.get(k) != v for k, v in expected.items() if k != "minimum_load_N"):
        raise ValueError("Changed edge-probe thresholds")
    points, loads, center, rotation, size = (np.asarray(v, float) for v in
        (points_world, normal_loads, center, rotation, half_size))
    if (points.ndim != 2 or points.shape[1:] != (3,) or loads.shape != (len(points),)
            or center.shape != (3,) or rotation.shape != (3, 3) or size.shape != (3,)
            or any(not np.isfinite(v).all() for v in (points, loads, center, rotation, size))
            or np.any(size <= 0) or np.any(loads < 0)
            or not math.isfinite(body_weight_N) or body_weight_N <= 0):
        raise ValueError("Invalid measured sole points/normal loads/shoe/BW")
    local = ((points - center) @ rotation) / size
    weight = np.where((local[:, 2] <= -.8) & (loads > 0), loads, 0.)
    total = float(weight.sum())
    medial_sign = 1 if probe["limb"] == "LEFT_FOOT" else -1
    sign = medial_sign * (1 if probe["side"] == "medial" else -1)
    x = sign * local[:, 0]
    fraction = float(weight[x >= .6].sum() / total) if total > 0 else 0.
    centroid = float(weight @ x / total) if total > 0 else 0.
    minimum = .15 * body_weight_N
    valid = bool(support_valid and friction_valid and stable and math.isfinite(slip_m_s)
        and 0 <= slip_m_s <= .01 and total >= minimum
        and fraction >= .70 and centroid >= .50)
    return dict(static_qualified_sample=valid, sole_load_N=total, minimum_load_N=minimum,
        dominant_fraction=fraction, signed_centroid=centroid,
        normalized_shoe_local_points=local.tolist(), bottom_weights_N=weight.tolist(),
        yaw_rad=float(math.atan2(rotation[1, 0], rotation[0, 0])))


def _backend():
    from .natural_stance import admit_pose
    from .whole_body_motion import reference_frames
    from .whole_body_reference import solve_whole_body_reference
    import mujoco
    return SimpleNamespace(admit_pose=admit_pose, reference_frames=reference_frames,
        solve=solve_whole_body_reference, data=mujoco.MjData, kinematics=mujoco.mj_kinematics)


def author_bank(c, budget, source):
    """One explicit probe, charged BEFORE each solve, admission and inner prior.

    A different roll is a new explicit job, not an automatic successful fallback.
    The source bank is retained for strict H8-factory reconstruction/authentication.
    """
    if c.get("mode") != "pose_opt" or c.get("operation") != "edge_author":
        raise ValueError("Edge authoring is POSE_OPT static reference only")
    limb = {"LF": "LEFT_FOOT", "RF": "RIGHT_FOOT"}.get(c.get("probe_limb"))
    probe = probe_spec(limb, c.get("edge_side"), c.get("edge_roll_deg", 5))
    candidate = c.get("candidate", 0)
    if type(candidate) is not int or not 0 <= candidate < len(source["starts"]) or "edge_probe" in source:
        raise ValueError("Require one original H8 source candidate")
    budget.check()
    model, _, scene, profile, _, metadata = _source_fixture(source)
    b = _backend()
    seed = layout._vector(source["starts"][candidate]["qpos"], 32)
    root, frames = b.reference_frames(model, seed)
    cold = b.data(model)
    cold.qpos[:] = seed
    b.kinematics(model, cold)
    shoe = cold.geom(limb.lower() + "_geom")
    supports = dict(frames)
    supports[Limb(limb)] = edge_frame(shoe.xpos, np.asarray(shoe.xmat).reshape(3, 3),
        limb, probe["side"], probe["roll_deg"])
    waist = {n: float(seed[int(model.joint(n).qposadr[0])]) for n in
        ("waist_yaw", "waist_pitch", "waist_roll")}
    optimizer_calls = 0

    def charge():
        nonlocal optimizer_calls
        budget.check()
        budget.charge("optimizer_updates")
        optimizer_calls += 1

    charge()
    solved = b.solve(model, scene, profile, seed.copy(), dict(scene.start_configuration),
        root_target=root, waist_target=waist, support_frames=supports, max_iterations=64, tolerance=1e-6)
    if not solved.converged:
        raise ValueError("Edge geometry reference rejected: " + solved.reason)
    charge()
    entry = b.admit_pose(model, scene, profile, np.asarray(solved.qpos), before_optimizer=charge)
    pose = layout._vector(entry["qpos"], 32)
    bank = {k: deepcopy(source[k]) for k in ("schema", "fixture", "layout", "physical_parameters",
        "model_xml_sha256", "controller", "tasks")}
    metadata = deepcopy(metadata)
    metadata.update(seed_qpos=pose.tolist(), physical_validated=False, native_steps=0)
    entry.update(id="edge_" + limb.lower() + "_" + probe["side"] + "_" + str(probe["roll_deg"]),
        split=source["starts"][candidate]["split"], family="nominal", physical_validated=False,
        physical_qualified=False, role="unoptimized_ppo_start")
    weight = float(model.body_subtreemass[model.body("climber_root").id]) * float(np.linalg.norm(model.opt.gravity))
    probe["minimum_load_N"] = .15 * weight
    bank.update(fixture_metadata=metadata, starts=[entry], rejected=[], physical_qualified=False,
        edge_probe=probe, edge_source_bank=deepcopy(source),
        authoring=dict(complete=True, physical_qualified=False, native_steps=0, optimizer_calls=optimizer_calls,
            scope="static_original_scene_shoe_roll_reference_only_not_edge_layout_generalization",
            fallback="none; request a separate explicit 3/8 degree probe if 5 degrees fails"))
    return bank


def make_fixture(bank, profile=None):
    """Strict original H8 scene/XML factory, with only an admitted cold pose replaced."""
    probe = bank["edge_probe"]
    expected = probe_spec(probe["limb"], probe["side"], probe["roll_deg"])
    if (any(probe.get(k) != v for k, v in expected.items() if k != "minimum_load_N")
            or not math.isfinite(probe["minimum_load_N"]) or probe["minimum_load_N"] <= 0
            or bank.get("physical_qualified") is not False or len(bank["starts"]) != 1):
        raise ValueError("Invalid unqualified edge probe")
    source = bank["edge_source_bank"]
    if "edge_probe" in source:
        raise ValueError("Edge source must be an original H8 bank")
    for key in ("schema", "fixture", "layout", "physical_parameters", "model_xml_sha256", "controller", "tasks"):
        if bank[key] != source[key]:
            raise ValueError("Edge probe changed original H8 " + key)
    metadata = bank["fixture_metadata"]
    for key in ("scene", "profile", "mjcf_xml", "model_xml_sha256", "profile_sha256", "layout_metadata"):
        if metadata[key] != source["fixture_metadata"][key]:
            raise ValueError("Edge probe changed original H8 semantic identity: " + key)
    pose = layout._vector(metadata["seed_qpos"], 32)
    entry = bank["starts"][0]
    if (entry["qpos"] != metadata["seed_qpos"] or entry["contacts"] != metadata["scene"]["start_configuration"]
            or entry.get("physical_qualified") is not False or entry.get("physical_validated") is not False
            or metadata.get("physical_validated") is not False or metadata.get("native_steps") != 0):
        raise ValueError("Edge source cold seed/admission binding mismatch")
    for name in ("preload", "stance_feedforward"):
        layout._vector(entry[name], 25)
    model, data, scene, physical, _, _ = _source_fixture(source, profile)
    weight = float(model.body_subtreemass[model.body("climber_root").id]) * float(np.linalg.norm(model.opt.gravity))
    if not math.isclose(probe["minimum_load_N"], .15 * weight, rel_tol=0, abs_tol=1e-8):
        raise ValueError("Edge minimum load differs from actual baseline BW")
    xml_hash = hashlib.sha256(metadata["mjcf_xml"].encode()).hexdigest()
    if xml_hash != bank["model_xml_sha256"] or _digest(physical.to_dict()) != metadata["profile_sha256"]:
        raise ValueError("Edge XML/profile mismatch")
    return model, data, scene, physical, pose.copy(), deepcopy(metadata)


def _source_fixture(source, profile=None):
    if "contact_adoption" in source:
        from .contact_task_contact import make_fixture
        return make_fixture(source, profile)
    if "contact_variant" in source:
        raise ValueError("Edge derivatives require explicit adoption, not diagnostic promotion")
    return layout.make_fixture(source, profile)
