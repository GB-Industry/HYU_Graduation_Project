"""Experimental bounded Stage6 task, not a route or a feasibility oracle.

The Stage5.3 physical source and upper hand holds are retained. An additional
upper right step permits different moving feet and support redistribution.
Targets are declarations only; neither mirror symmetry nor membership certifies
native success. The environment never prescribes their execution order.
"""
from dataclasses import replace
import hashlib
import xml.etree.ElementTree as ET

import mujoco

from .ascending_sequence import make_ascending_fixture
from .contact_geometry import canonical_geometry
from .mjcf_builder import build_mjcf
from .schema import Limb


UPPER_HAND_TARGETS = {
    Limb.LEFT_HAND: frozenset(("left_reach_target",)),
    Limb.RIGHT_HAND: frozenset(("reach_target",)),
}
UPPER_STEP_TARGETS = frozenset(("foot_target", "right_foot_target"))
GOAL_RISE_M = .07


def make_rl_fixture(profile=None, timestep=.002):
    """Return model, fresh data, fixed scene, profile, admitted-source seed, inputs.

    Every profile sees the same world geometry. Seed recomputation and subsequent
    native source admission are separate from target feasibility. Production MJCF
    owns all masses, motor limits, collision pairs and hand-only equalities.
    """
    original_model, _, scene, profile, seed, _ = make_ascending_fixture(profile, timestep)
    left_source = scene.region(scene.start_configuration[Limb.LEFT_FOOT])
    right_source = scene.region(scene.start_configuration[Limb.RIGHT_FOOT])
    left_target = scene.region("foot_target")
    delta = tuple(b - a for a, b in zip(left_source.position, left_target.position))
    # Either stance shoe can rotate into an unused raised ledge. Half of
    # the compiled shoe width adds clearance without the wide-stance load/slip
    # failure of the separately tested full-width offset.
    right_clearance = float(original_model.geom("right_foot_geom").size[0])
    scene = replace(scene, contact_regions=tuple(
        replace(r, position=(r.position[0] - right_clearance, *r.position[1:]))
        if r.id == "foot_target" else r for r in scene.contact_regions))
    right_target = replace(left_target, id="right_foot_target", position=(
        right_source.position[0] - delta[0] + right_clearance,
        right_source.position[1] + delta[1],
        right_source.position[2] + delta[2]))
    scene = replace(scene, contact_regions=(*scene.contact_regions, right_target),
                    goal_regions=("reach_target", "left_reach_target", "foot_target", "right_foot_target"))
    tree = ET.fromstring(build_mjcf(scene, profile))
    tree.find("option").attrib.update(timestep=str(timestep), iterations="100", tolerance="1e-10")
    xml = ET.tostring(tree, encoding="unicode")
    model = mujoco.MjModel.from_xml_string(xml)
    inputs = {"fixture": "bounded_rl_stage6a", "profile": profile.to_dict(), "scene": scene.to_dict(),
              "seed_qpos": tuple(float(v) for v in seed), "dt_s": timestep,
              "model_xml_sha256": hashlib.sha256(xml.encode()).hexdigest(),
              "goal_rise_m": GOAL_RISE_M,
              "additional_right_step_clearance_m": right_clearance,
              "upper_hand_targets": {l.value: sorted(h) for l, h in UPPER_HAND_TARGETS.items()},
              "upper_step_targets": sorted(UPPER_STEP_TARGETS),
              "contact_geometry": {r.id: canonical_geometry(r) for r in scene.contact_regions}}
    return model, mujoco.MjData(model), scene, profile, seed, inputs
