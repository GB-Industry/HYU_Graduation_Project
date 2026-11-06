"""One unqualified next-limb hybrid from original eight-hold C0; no execution."""
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from .hybrid_options import HOLD_IDS, fingerprint
from .motor_cases import case_fixture
from .motor_env import MotorEnv, ROUTE
from .motor_skill import MotorSkillSpec
from .motor_teacher import CommandGuide
from .native_skill_evidence import CAPABILITIES, SOURCE, sha
from .schema import Limb


def _identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def build_single_hybrid_owner(library, domain, budget, *, limb="RIGHT_HAND", target="reach_target",
                               nominal_move_index=1, refine_hand=None,direct_motor_rates=False):
    """Return env, guide, manifest WITHOUT reset/rebase or qualification.

    Parent must call env.reset(), then guide.rebase_at_admitted_source(env), under
    its own meter. No additional holds, live state inputs or historical restarts.
    """
    if getattr(budget, "native_guard_installed", False) is not True:
        raise PermissionError("External campaign authority and global Native meter required")
    if not callable(getattr(budget, "charge", None)):
        raise TypeError("A live budget with charge(counter, amount=1) is required")
    try:
        limb = Limb(limb)
    except (TypeError, ValueError):
        raise ValueError("limb must name an actual Limb") from None
    if (type(nominal_move_index) is not int or not 0 <= nominal_move_index < 4
            or ROUTE[nominal_move_index][0] != limb):
        raise ValueError("nominal_move_index must match the chosen moving limb")
    if not isinstance(target, str) or target not in HOLD_IDS:
        raise ValueError("Target must belong to the original eight-hold world")
    witness = library.witnesses[domain]
    if refine_hand is not None and type(refine_hand) is not bool:raise ValueError("Explicit refinement flag required")
    if type(direct_motor_rates) is not bool:raise ValueError("Explicit motor owner version")
    config = witness["config"]
    if config["support_feedback"] is not True or config["cartesian_feedback"] is not True:
        raise ValueError("Single option requires the maintained support/Cartesian hybrid recipe")
    model, _, scene, profile, seed, inputs = case_fixture(config["profile"], config["world"], config["dt"])
    source_contacts = dict(zip(Limb, SOURCE))
    if ({r.id for r in scene.contact_regions} != set(HOLD_IDS)
            or dict(scene.start_configuration) != source_contacts
            or tuple(float(getattr(profile, k)) for k in CAPABILITIES) != tuple(witness["capabilities"])
            or inputs["model_xml_sha256"] != witness["model_sha256"]):
        raise ValueError("Single option requires the exact original model/profile/eight-hold C0")
    env = MotorEnv(budget=budget, mode="single", route=((limb, target),), interrupt_on_move=True,direct_motor_rates=direct_motor_rates,
        spec=MotorSkillSpec(timestep_s=config["dt"], episode_s=config["episode_s"]),
        fixture_factory=lambda *a, **kw: (model, mujoco.MjData(model), scene, profile, np.array(seed, copy=True), inputs))
    recipe = {k: config[k] for k in ("tempo", "support_feedback", "cartesian_feedback", "landing_load", "event_guidance")}
    recipe.update(refine_hand=config.get("refine_hand", False), refine_tail=config.get("refine_tail", False))
    if refine_hand is not None:recipe["refine_hand"]=refine_hand
    guide = CommandGuide(config["guide"], expected_sha256=config["guide_sha256"], expected_bundle=config["guide_files"],
        nominal_move_indices=(nominal_move_index,), nominal_target_ids=tuple(h for _, h in ROUTE), **recipe)
    guide.source_clearance = config["source_clearance"]
    env.feedforward_provider = guide.feedforward
    recipe.update(mode="single", limb=limb.value, target=target, nominal_move_indices=[nominal_move_index],
        direct_motor_rates=direct_motor_rates,
        source_clearance=guide.source_clearance, guide=str(config["guide"]), guide_sha256=config["guide_sha256"],
        guide_files=dict(config["guide_files"]), nominal_target_ids=list(guide.nominal_target_ids),
        dt=config["dt"], episode_s=config["episode_s"], interrupt_on_move=True,
        source_rebase="explicit_admitted_C0_motor_deltas_v1", foot_transit_clearance_m=None)
    world = scene.to_dict()
    source = dict(contacts={l.value: h for l, h in scene.start_configuration.items()},
        seed_qpos=tuple(float(v) for v in seed), origin="static_case_fixture_seed_not_live_pose")
    root = Path(__file__).resolve().parents[2]
    paths = {p for p in witness["source_pins"] if p.startswith("src/boulder_v1/")}
    paths.update("src/boulder_v1/" + name for name in
        ("single_option.py", "motor_env.py", "motor_teacher.py", "motor_cases.py", "mjcf_builder.py"))
    pins = {p: sha(root / p) for p in sorted(paths)}
    manifest = dict(schema="boulder_single_hybrid_owner_v1", domain=domain, model_xml_sha256=inputs["model_xml_sha256"],
        compiled_model_sha256=hashlib.sha256(env._model_identity).hexdigest(), mujoco_version=mujoco.__version__,
        profile=profile.to_dict(), profile_sha256=_identity(profile.to_dict()), world=world, world_sha256=_identity(world),
        source=source, source_sha256=_identity(source), recipe=recipe, recipe_sha256=_identity(recipe),
        source_pins=pins, implementation_sha256=fingerprint(pins), episodes=0, native_steps=0,
        rebase_required_after_reset=True, controller_qualified=False, physical_success=False,
        qualification="unexecuted_single_option_requires_parent_native_positive_control",
        known_limitations=["Historical segment success does not qualify this different source contact/history.",
            "Stance motors follow segment deltas from C0, not its historical post-LF stance; support may fail.",
            "Moving-hand Cartesian path remains nominal; existing capture, separation and readiness gates are unchanged.",
            "No native state/reference adoption, qualified graph edge, HL benefit or physical success is claimed."])
    return env, guide, manifest
