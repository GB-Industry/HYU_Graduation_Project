"""Unqualified Native first-foot choices in ONE explicitly compiled physical world.

Construction only: no reset, source hold, integration, training or accounting.
The external campaign owns all execution and must supply a live global meter.
Neither this factory nor its manifest adds qualified edges to the hybrid library.
"""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .contact_geometry import canonical_geometry
from .hybrid_options import fingerprint
from .mjcf_builder import build_mjcf
from .motor_cases import case_fixture
from .motor_env import MotorEnv, ROUTE
from .motor_skill import MotorSkillSpec
from .motor_teacher import CommandGuide, FOOT_TRANSIT_VERSION, _validate_foot_transit
from .native_skill_evidence import CAPABILITIES, sha
from .schema import Affordance, Limb, SourceType


SCHEMA = "boulder_native_branch_owner_v1"
ALTERNATIVE_TARGET = "alternative_foot_target"
# Offsets from the original LF target centre, in fixed world metres. These are
# NOT profile-scaled. Even the near hold is outboard of the initial shoe/body.
LAYOUT_DELTAS_M = {"nominal": (-.14, 0., 0.), "near": (-.14, 0., -.02), "far": (-.18, 0., .02),
    "forward": (0., .22, 0.)}
NOMINAL_TARGET_IDS = tuple(target for _, target in ROUTE)


def branch_scene(scene, layout="near"):
    """Append a fixed STEP box without changing any original region or source."""
    if not isinstance(layout, str) or layout not in LAYOUT_DELTAS_M:
        raise ValueError("layout must be nominal, near or far")
    original = scene.region("foot_target")
    if (original.source_type != SourceType.HOLD or Affordance.STEP not in original.affordances
            or original.half_size is None or ALTERNATIVE_TARGET in {r.id for r in scene.contact_regions}
            or original.id in scene.start_configuration.values()):
        raise ValueError("Require an unoccupied original STEP box and no existing alternative")
    alternative = replace(original, id=ALTERNATIVE_TARGET, affordances=frozenset((Affordance.STEP,)),
        position=tuple(p + d for p, d in zip(original.position, LAYOUT_DELTAS_M[layout])))
    return replace(scene, contact_regions=(*scene.contact_regions, alternative),
        goal_regions=(*scene.goal_regions, ALTERNATIVE_TARGET))


def _identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def build_branch_owner(library, domain, budget, *, target_choice="original", layout="near",
                       foot_transit_clearance_m=None, foot_transit_lift_limit_m=.04, tempo=None):
    """Return ``(env, guide, manifest)`` without admitting or advancing a source.

    ``library.witnesses[domain]`` supplies the maintained case profile/world and
    pinned hybrid guide recipe, exactly as build_current_owner does. Layout only
    places the additional hold. Both choices compile the SAME XML and retain the
    SAME static case seed. The alternative uses nominal first-LF guide samples,
    shifted toward its actual world target by the existing Cartesian feedback.
    No live pose/reference/solver/fatigue snapshot is accepted or adopted.
    """
    if getattr(budget, "native_guard_installed", False) is not True:
        raise PermissionError("External campaign authority and global Native meter required")
    if not callable(getattr(budget, "charge", None)):
        raise TypeError("A live budget with charge(counter, amount=1) is required")
    if not isinstance(target_choice, str) or target_choice not in ("original", "alternative"):
        raise ValueError("target_choice must be original or alternative")
    if not isinstance(layout, str) or layout not in LAYOUT_DELTAS_M:
        raise ValueError("layout must be nominal, near or far")
    if tempo is not None and (type(tempo) not in (int,float) or not .75<=tempo<=1.):raise ValueError("Bounded explicit branch tempo required")
    _validate_foot_transit(foot_transit_clearance_m, foot_transit_lift_limit_m)
    witness = library.witnesses[domain]
    config = witness["config"]
    if config["support_feedback"] is not True or config["cartesian_feedback"] is not True:
        raise ValueError("Branch choices require the maintained support and Cartesian hybrid, not clearance-only guidance")
    base_model, _, scene, profile, seed, inputs = case_fixture(config["profile"], config["world"], config["dt"])
    if (tuple(float(getattr(profile, k)) for k in CAPABILITIES) != tuple(witness["capabilities"])
            or inputs["model_xml_sha256"] != witness["model_sha256"]):
        raise ValueError("Case profile/model differs from the supplied domain recipe")
    scene = branch_scene(scene, layout)
    tree = ET.fromstring(build_mjcf(scene, profile))
    tree.find("option").attrib.update(timestep=str(config["dt"]), iterations="100", tolerance="1e-10")
    xml = ET.tostring(tree, encoding="unicode")
    model = mujoco.MjModel.from_xml_string(xml)
    if (model.nq, model.nv, model.nu) != (base_model.nq, base_model.nv, base_model.nu):
        raise ValueError("Additional fixed hold changed motor/state dimensions")
    seed = np.array(seed, dtype=float, copy=True)
    # Only the NEW obstacle at the static seed is checked here, including proxy
    # geoms whose collision masks are disabled. This is not source qualification.
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = seed
    mujoco.mj_kinematics(model, scratch)
    extra = model.geom("geom_" + ALTERNATIVE_TARGET).id
    root = model.body("climber_root").id
    gaps = {model.geom(g).name: float(mujoco.mj_geomDistance(model, scratch, g, extra, 10., None))
        for g in range(model.ngeom) if model.body_rootid[model.geom_bodyid[g]] == root}
    if not gaps or any(not np.isfinite(gap) or not .001 < gap < 10. for gap in gaps.values()):
        raise ValueError("Extra hold lacks >1 mm static seed shoe/body clearance; no relocation or retry")
    target = "foot_target" if target_choice == "original" else ALTERNATIVE_TARGET
    route = ((Limb.LEFT_FOOT, target),)
    model_sha = hashlib.sha256(xml.encode()).hexdigest()
    fixture_inputs = dict(inputs, mjcf_xml=xml, model_xml_sha256=model_sha, scene=scene.to_dict(),
        seed_qpos=tuple(float(v) for v in seed), route=[(l.value, h) for l, h in route],
        branch_layout=layout, branch_target_choice=target_choice,
        physical_success=False, native_steps=0,
        scope="Unqualified fixed-world branch construction; no source admission or Native execution")
    env = MotorEnv(budget=budget, spec=MotorSkillSpec(timestep_s=config["dt"], episode_s=config["episode_s"]),
        mode="first_foot", interrupt_on_move=True, route=route,
        fixture_factory=lambda *args, **kwargs: (model, mujoco.MjData(model), scene, profile, seed, fixture_inputs))
    recipe = {k: config[k] for k in ("tempo", "support_feedback", "cartesian_feedback", "landing_load", "event_guidance")}
    if tempo is not None:recipe["tempo"]=float(tempo)
    recipe.update(refine_hand=config.get("refine_hand", False), refine_tail=config.get("refine_tail", False))
    if foot_transit_clearance_m is not None:
        recipe.update(foot_transit_clearance_m=float(foot_transit_clearance_m),
            foot_transit_lift_limit_m=float(foot_transit_lift_limit_m))
    guide = CommandGuide(config["guide"], expected_sha256=config["guide_sha256"],
        expected_bundle=config["guide_files"], nominal_target_ids=NOMINAL_TARGET_IDS, **recipe)
    guide.source_clearance = config["source_clearance"]
    if foot_transit_clearance_m is not None:
        transit = guide.prepare_foot_transit(env)
        recipe["foot_transit_source_version"] = FOOT_TRANSIT_VERSION
    env.feedforward_provider = guide.feedforward
    recipe.update(source_clearance=guide.source_clearance, guide=str(config["guide"]),
        guide_sha256=config["guide_sha256"], guide_files=dict(config["guide_files"]),
        nominal_target_ids=list(NOMINAL_TARGET_IDS), mode="first_foot", route=fixture_inputs["route"],
        dt=config["dt"], episode_s=config["episode_s"], interrupt_on_move=True)
    world = scene.to_dict()
    source = dict(contacts={l.value: h for l, h in scene.start_configuration.items()},
        seed_qpos=fixture_inputs["seed_qpos"], origin="static_case_fixture_seed_not_live_pose",
        base_model_xml_sha256=inputs["model_xml_sha256"])
    root_path = Path(__file__).resolve().parents[2]
    paths = {p for p in witness["source_pins"] if p.startswith("src/boulder_v1/")}
    paths.update("src/boulder_v1/" + name for name in
        ("branch_skills.py", "motor_cases.py", "motor_env.py", "motor_teacher.py", "mjcf_builder.py", "foot_realism.py"))
    pins = {p: sha(root_path / p) for p in sorted(paths)}
    manifest = dict(schema=SCHEMA, domain=domain, target_choice=target_choice, target_id=target, layout=layout,
        model_xml_sha256=model_sha, compiled_model_sha256=hashlib.sha256(env._model_identity).hexdigest(),
        mujoco_version=mujoco.__version__, base_model_xml_sha256=inputs["model_xml_sha256"],
        profile=profile.to_dict(), profile_sha256=_identity(profile.to_dict()),
        world=world, world_sha256=_identity(world), source=source, source_sha256=_identity(source),
        recipe=recipe, recipe_sha256=_identity(recipe), source_pins=pins, implementation_sha256=fingerprint(pins),
        targets={r.id: dict(center_xyz_m=r.position, foot_site_xyz_m=canonical_geometry(r).foot_frame.position,
            half_size_m=r.half_size) for r in (scene.region("foot_target"), scene.region(ALTERNATIVE_TARGET))},
        extra_hold_seed_clearance_m=gaps, episodes=0, native_steps=0, controller_qualified=False,
        physical_success=False, qualification="unexecuted_candidate_requires_new_positive_controls",
        known_limitations=["Static extra-hold clearance is not loaded source admission or swing-path clearance.",
            "The unselected hold remains collidable; crossing it may cause contact rejection.",
            "Nominal LF path plus bounded Cartesian correction may fail to reach/load the alternative.",
            "Both choices need new metered Native positive controls in this same world and source history.",
            "No qualified library edges, multi-option live branching, HL benefit or learned-policy evidence is created."])
    if foot_transit_clearance_m is not None:
        manifest["foot_transit"] = transit
        manifest["known_limitations"].append("Sampled scalar overflight is not continuous collision/tracking or motor-timing qualification; runtime exit failures abort, not extend landing time.")
    return env, guide, manifest
