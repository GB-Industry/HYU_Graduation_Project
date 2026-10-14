#!/usr/bin/env python3
"""Bounded morphology diagnosis, not optimization, training or certification.

Saved states are used only by the read-only motion audit. Every new episode
recomputes its source with the stock fixture and executes stock native dynamics.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import time

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from boulder_v1.ascending_sequence import make_ascending_fixture, run_ascending_sequence
from boulder_v1.morphology_envelope import study_profiles
from boulder_v1.rl_env import BoulderEnv
from boulder_v1.rl_fixture import make_rl_fixture
from boulder_v1.schema import ClimberProfile
from boulder_v1.static_state import _integration_state
from boulder_v1.support import (FORCE_TOLERANCE, MAX_SLIP_SPEED, MIN_FOOT_LOAD,
                                MIN_NORMAL_ALIGNMENT, fresh_data)
from scripts.compare_strategies import ROUTES
from scripts.render_clean_transfers import _matching_fixture
from scripts.transfer_motion_audit import audit_motion
from scripts.validate_transfers import _move_summary
from scripts.validate_whole_body import _evidence_value, _finite_evidence, _model_hash

SCOPE = ("One fixed route A per declared morphology; local candidate rejection and native "
         "controller failure are not global physical infeasibility. No PPO or training readiness claim.")
ARCHIVES = (
    "outputs/stage6b0-strategies-longer/longer_g850_f0.01_r0.1_symmetric_A.json",
    "outputs/stage6b0-strategies-longer/longer_g850_f0.01_r0.1_symmetric_B.json",
    "outputs/stage6b0-ascent-preservation/longer_fast_2ms.json",
)


def diagnostic_profiles():
    """Exact B0 limb bank, plus ONE typical-length ROM variant; no tuning."""
    bank = study_profiles()
    return {name: replace(bank[name], grip_recovery_rate=.1) for name in ("longer", "shorter")} | {
        "typical_rom95": replace(bank["baseline"], name="typical_rom95", rom_scale=.95,
                                 grip_recovery_rate=.1)}


def source_hashes():
    paths = [*sorted((ROOT / "src/boulder_v1").glob("*.py")),
             *sorted((ROOT / "scripts").glob("*.py"))]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def model_facts(model):
    root = model.body("climber_root").id
    bodies = [i for i in range(model.nbody) if model.body_rootid[i] == root]
    return {"dimensions": {k: int(getattr(model, k)) for k in ("nq", "nv", "nu", "neq")},
            "compiled_model_sha256": _model_hash(model),
            "compiled_rom_rad": {model.joint(j).name: model.jnt_range[j].tolist()
                                 for j in range(model.njnt) if model.jnt_limited[j]},
            "actuator_joints": [model.joint(int(j)).name for j in model.actuator_trnid[:, 0]],
            "motor_gears": model.actuator_gear.tolist(), "motor_ctrlrange": model.actuator_ctrlrange.tolist(),
            "body_mass_kg": {model.body(i).name: float(model.body_mass[i]) for i in bodies},
            "body_inertia": {model.body(i).name: model.body_inertia[i].tolist() for i in bodies},
            "body_pos": {model.body(i).name: model.body_pos[i].tolist() for i in bodies},
            "humanoid_geoms": {model.geom(i).name: {"size": model.geom_size[i].tolist(),
                                "pos": model.geom_pos[i].tolist(), "type": int(model.geom_type[i])}
                               for i in range(model.ngeom) if model.geom_bodyid[i] in bodies},
            "climber_mass_kg": float(model.body_subtreemass[root]),
            "equality_names": [model.equality(i).name for i in range(model.neq)]}


def foot_measurements(foot, own_region):
    """Meter compressed own contacts, without relabeling aggregate Fn as own Fn."""
    contacts = foot.get("contacts", [])
    own = [c for c in contacts if c["region_id"] == own_region
           and c["surface_geom"] == "geom_" + own_region]
    loaded = [c for c in own if c["normal_force"] > FORCE_TOLERANCE]
    admissible = [c for c in own if c["admissible"]]
    fn = sum(c["normal_force"] for c in admissible)
    geometry_supported = ("geom_" + own_region in foot.get("support_surfaces", [])
                          and fn > MIN_FOOT_LOAD
                          and all(c["tangential_speed"] <= MAX_SLIP_SPEED for c in admissible))
    return {"own_region": own_region, "own_contact_count": len(own),
            "own_normal_force_N": sum(c["normal_force"] for c in own),
            "own_admissible_normal_force_N": fn, "supported_hold_geometry": geometry_supported,
            "max_loaded_speed_m_s": max((c["tangential_speed"] for c in loaded), default=None),
            "max_loaded_friction_utilization": max((c["friction_utilization"] for c in loaded), default=None),
            "loaded_friction_coefficients": sorted({c["friction"] for c in loaded}),
            "min_loaded_sole_alignment": min((c["sole_alignment"] for c in loaded), default=None),
            "min_loaded_surface_alignment": min((c["surface_alignment"] for c in loaded), default=None),
            "loaded_contacts_admissible": all(c["admissible"] for c in loaded),
            "contacting": foot.get("contacting"), "supporting": foot.get("supporting"),
            "slipping": foot.get("slipping"), "support_regions": foot.get("support_regions"),
            "support_surfaces": foot.get("support_surfaces"),
            "measurement_valid": foot.get("measurement_valid")}


def diagnose_action(action):
    move, selection = action.get("move") or {}, action.get("candidate_selection") or {}
    result = {"status": action["info"]["status"], "scope": SCOPE}
    if not move:
        assessments = [{"name": name, "classification": a["classification"], "reason": a["reason"],
                        "geometric_feasible": a.get("geometric_feasible"),
                        "support_feasible": a.get("support_feasible"),
                        "active_rom_limits": (a.get("diagnostics") or {}).get("active_rom_limits", [])}
                       for name, a in selection.get("assessments", [])]
        result.update(stage="IK_CANDIDATE", classification="LOCAL_REFERENCE_REJECTION",
                      candidates=assessments, native_action_steps=0)
        return result
    guard = move.get("guard_failure") or {}
    phase = (action.get("terminal_observation") or {}).get("phase")
    if phase is None:
        phases = move.get("phases") or []
        phase = (phases[-1].get("phase") if isinstance(phases[-1], dict) else phases[-1]) if phases else None
    native_time = action["info"]["native_time_s"]
    epoch = guard.get("force_epoch")
    dt = action.get("dt_s", .002)
    intent = action.get("initial_contacts") or (move.get("support_admission") or {}).get("contacts", {})
    moving = action["limb"]
    feet = {}
    for limb, foot in guard.get("feet", {}).items():
        own = intent.get(limb)
        if limb == moving:
            own = action["target"] if phase in ("LANDING", "LOAD", "SETTLE") else move.get("source")
        if own is not None:
            feet[limb] = foot_measurements(foot, own)
    symptoms = []
    if guard.get("unintended_contacts"):
        symptoms.append("UNINTENDED_LOADED_BODY_CONTACT")
    for limb, foot in feet.items():
        if foot["measurement_valid"] is False:
            symptoms.append(limb + "_INVALID_MEASUREMENT")
        if foot["max_loaded_speed_m_s"] is not None and foot["max_loaded_speed_m_s"] > MAX_SLIP_SPEED:
            symptoms.append("NATIVE_STANCE_FOOT_SLIP" if limb != moving else "NATIVE_MOVING_FOOT_SLIP")
        if not foot["loaded_contacts_admissible"]:
            symptoms.append(limb + "_FRICTION_OR_ALIGNMENT_FAILURE")
        if limb != moving and not foot["supported_hold_geometry"]:
            symptoms.append(limb + "_OWN_SUPPORT_GUARD_FAILURE")
    if any(not h.get("valid") or not h.get("active") for h in guard.get("hands", {}).values()):
        symptoms.append("NATIVE_HAND_GUARD_FAILURE")
    classification = ("PHYSICAL_TRANSFER_SUCCESS" if move.get("success") else
                      "NATIVE_STANCE_FOOT_SLIP" if "NATIVE_STANCE_FOOT_SLIP" in symptoms
                      and not guard.get("unintended_contacts") else
                      symptoms[0] if symptoms else "NATIVE_CONTROLLER_OR_ADMISSION_FAILURE")
    allowed = dict(intent)
    if moving.endswith("FOOT"):
        allowed.pop(moving, None)
        if phase == "SOURCE_STABILIZE" or phase in ("UNLOAD", "LIFT") and not move.get("released"):
            allowed[moving] = move.get("source")
        elif phase in ("LANDING", "LOAD", "SETTLE"):
            allowed[moving] = action["target"]
    result.update(stage="SOURCE_CONTROL_OR_NATIVE_TRANSFER", classification=classification,
                  symptoms=symptoms, phase=phase, native_action_steps=move.get("steps"),
                  guard_native_time_s=native_time if guard else None,
                  force_epoch=epoch, force_solve_time_s=(native_time - dt if epoch == "applied_preintegration_solve"
                                                       else native_time) if guard else None,
                  force_time_scope="Applied forces precede integration; endpoint forces are separately solved",
                  allowed_body_contact_pairs=[[limb.lower() + "_geom", "geom_" + hold]
                                              for limb, hold in allowed.items() if hold is not None],
                  feet=feet, hands=guard.get("hands"), guard_failure=guard)
    return result


def archive_comparison():
    """Only parse/audit archived measurements; never resume their dynamics."""
    hashes, records = source_hashes(), []
    for relative in ARCHIVES:
        path = ROOT / relative
        with path.open() as stream:
            saved = json.load(stream)
        record = {"path": relative, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                  "kind": "ARCHIVED_NATIVE_MEASUREMENTS", "status": saved["status"],
                  "profile": saved["profile"], "fixture_inputs": saved["fixture_inputs"]}
        if "actions" in saved:
            record.update(source_valid=saved["source_valid"], evidence_valid=saved["evidence_valid"],
                          goal_reached=saved["goal_reached"], source_time_s=saved["source_info"]["native_time_s"],
                          source_readiness=saved["source_info"]["readiness"],
                          source_fatigue=saved["source_fatigue"],
                          actions=[diagnose_action(a) for a in saved["actions"]])
        else:
            model, _, _, _, _ = _matching_fixture(saved, .002, "ascending")
            audit = audit_motion(model, saved)
            modules = saved.get("provenance", {}).get("modules", {})
            changed = [item["file"] for item in modules.values()
                       if str(Path(item["file"]).relative_to(ROOT)) in hashes
                       and hashes[str(Path(item["file"]).relative_to(ROOT))] != item["sha256"]]
            record.update(native_success=saved["success"], validation=saved.get("validation"),
                          source_time_s=saved["initial_state"]["time"],
                          source_readiness=saved["initial_static"]["readiness"],
                          source_hash_mismatches=changed,
                          current_code_certificate=False,
                          physics_core_hashes_match=not any(Path(p).name != "rl_env.py" for p in changed),
                          audit_scope="Read-only FK/COM of saved native poses, not new native execution",
                          actual_vertical_progress_m={name: item["displacement_world_m"][2]
                              for name, item in audit["whole_case"]["bodies"].items()},
                          moves=[_move_summary(m) for m in saved["moves"]])
        records.append(record)
    return records


def run_rl_diagnosis(profile, dt=.002):
    started = time.perf_counter()
    env = BoulderEnv(profile, timestep=dt, fatigue_enabled=True, record_samples=False,
                     execution_mode="training", max_actions=3)
    facts = model_facts(env.model)
    result = {"kind": "FRESH_NATIVE_RL_EPISODE", "profile": profile.to_dict(), "dt_s": dt,
              "route": "A", "fixture_inputs": env.fixture_inputs, "model": facts,
              "scope": SCOPE, "actions": [], "source_valid": False}
    try:
        original, _, scene, _, seed, _ = make_ascending_fixture(profile, dt)
        original_facts = model_facts(original)
        compared = ("compiled_rom_rad", "actuator_joints", "motor_gears", "motor_ctrlrange",
                    "body_mass_kg", "body_inertia", "body_pos", "humanoid_geoms", "equality_names")
        result["stage53_fixture_comparison"] = {
            "same_humanoid_mechanics": {k: original_facts[k] == facts[k] for k in compared},
            "same_source_seed": bool(np.array_equal(seed, env._seed)),
            "same_start_configuration": scene.start_configuration == env.scene.start_configuration,
            "source_regions_unchanged": all(scene.region(h) == env.scene.region(h)
                                            for h in scene.start_configuration.values()),
            "target_region_changes": {r.id: {"stage53": r.to_dict(), "stage6": env.scene.region(r.id).to_dict()}
                                      for r in scene.contact_regions if r != env.scene.region(r.id)},
            "additional_regions": [r.to_dict() for r in env.scene.contact_regions
                                   if r.id not in {s.id for s in scene.contact_regions}]}
        observation, source = env.reset(seed=17)
        fatigue = _evidence_value(env.manager.fatigue_snapshot())
        result.update(source_info=_evidence_value(source), source_static=_evidence_value(env.initial_static),
                      source_fatigue=fatigue, source_valid=bool(env.initial_static["success"]
                          and source["readiness"]["ready"] and env.observation_space.contains(observation)
                          and all(s["step_count"] == round(2. / dt) for s in fatigue.values())))
        initial_root = env.data.qpos[:3].copy()
        initial_pelvis_z = float(fresh_data(env.model, env.data).body("pelvis").xpos[2])
        session = (env.model, env.data, env.manager)
        for limb, target in ROUTES["A"]:
            before = _integration_state(env.model, env.data).copy()
            before_fatigue = env.manager.fatigue_snapshot()
            contacts = _evidence_value(env.manager.contact_configuration())
            reference = env.reference
            action_id = env.action_index(limb, target)
            admitted = bool(env.action_masks()[action_id])
            observational = (np.array_equal(before, _integration_state(env.model, env.data))
                             and before_fatigue == env.manager.fatigue_snapshot())
            observation, reward, terminated, truncated, info = env.step(action_id)
            move = env.last_transfer
            after_fatigue = env.manager.fatigue_snapshot()
            steps = next(iter(after_fatigue.values())).step_count - next(iter(before_fatigue.values())).step_count
            action = _evidence_value({"limb": limb.value, "target": target, "dt_s": dt,
                "initial_contacts": contacts, "info": info, "reward": reward,
                "terminated": terminated, "truncated": truncated,
                "structurally_admitted": admitted, "queries_observational": observational,
                "native_action_intervals": steps, "initial_fatigue": before_fatigue,
                "final_fatigue": after_fatigue, "candidate_selection": env.last_selection,
                "same_owned_session": all(a is b for a, b in zip(session, (env.model, env.data, env.manager))),
                "clock_and_count": abs(info["action_duration_s"] - steps * dt) < 1e-8
                    and all(after_fatigue[l].step_count - before_fatigue[l].step_count == steps
                            for l in before_fatigue),
                "observation_space_contains": env.observation_space.contains(observation),
                "move": _move_summary(move) if move is not None else None,
                "terminal_observation": move.get("terminal_observation") if move is not None else None,
                "atomic_rejection": bool(steps == 0 and not info["physical_failure"]
                    and np.array_equal(before, _integration_state(env.model, env.data))
                    and before_fatigue == after_fatigue and reference is env.reference),
                "native_continuity": bool(move is None or (np.array_equal(before, move["initial_integration_state"])
                    and np.array_equal(_integration_state(env.model, env.data), move["final_integration_state"])))})
            action["diagnosis"] = diagnose_action(action)
            result["actions"].append(action)
            if terminated or truncated or not info["transfer_success"]:
                break
        result.update(status=info["status"], goal_reached=info["goal_reached"],
                      actual_root_net_vertical_gain_m=float(env.data.qpos[2] - initial_root[2]),
                      actual_pelvis_net_vertical_gain_m=float(fresh_data(env.model, env.data).body("pelvis").xpos[2]
                                                             - initial_pelvis_z),
                      rewarded_highwater_gain_m=info["pelvis_highwater_gain_m"])
    except Exception as error:
        result.update(status="DIAGNOSTIC_ERROR" if result["source_valid"] else "SOURCE_INITIALIZATION_FAILURE",
                      reason=f"{type(error).__name__}: {error}")
        if hasattr(env, "initial_static"):
            result["source_static"] = _evidence_value(env.initial_static)
    finally:
        result.update(native_time_s=float(env.data.time), warnings=[int(w.number) for w in env.data.warning],
                      final_fatigue=_evidence_value(env.manager.fatigue_snapshot()) if env.manager else {},
                      no_external_forces=not bool(env.data.qfrc_applied.any() or env.data.xfrc_applied.any()),
                      no_root_actuation=not bool(env.data.qfrc_actuator[:6].any()),
                      model_unchanged=facts["compiled_model_sha256"] == _model_hash(env.model),
                      wall_time_s=time.perf_counter() - started)
        env.close()
    result["finite_evidence"] = _finite_evidence(result)
    return _evidence_value(result)


def summarize_saved_native(output):
    """Recompile geometry to verify parity; do not adopt states or step dynamics."""
    with (output / "report.json").open() as stream:
        collected = json.load(stream)
    hashes = source_hashes()
    changed = [p for p, h in collected["source_hashes_start"].items() if hashes.get(p) != h]
    summary = {"scope": SCOPE, "kind": "READ_ONLY_NATIVE_DIAGNOSIS",
               "collection_source_hashes_stable": collected["source_hashes_stable"],
               "changed_since_collection": changed,
               "native_physics_and_controller_sources_current": not any(p != "scripts/diagnose_morphology.py"
                                                                          for p in changed),
               "new_dynamics_executed": False, "training_ready": False, "runs": [],
               "parity_scope": "Named bodies/geoms in compiled climber_root subtree only. "
                               "Supersedes whole-scene body-array comparisons in original collector records."}
    for name in diagnostic_profiles():
        path = output / f"{name}_rl_A.json"
        with path.open() as stream:
            native = json.load(stream)
        profile = ClimberProfile(**native["profile"])
        model, _, _, _, _, inputs = make_rl_fixture(profile, .002)
        original, _, _, _, _, _ = make_ascending_fixture(profile, .002)
        facts, stock = model_facts(model), model_facts(original)
        keys = ("compiled_rom_rad", "actuator_joints", "motor_gears", "motor_ctrlrange",
                "body_mass_kg", "body_inertia", "body_pos", "humanoid_geoms", "equality_names")
        parity = {k: facts[k] == stock[k] for k in keys}
        recompiled = (facts["compiled_model_sha256"] == native["model"]["compiled_model_sha256"]
                      and inputs["model_xml_sha256"] == native["fixture_inputs"]["model_xml_sha256"])
        actions = [{"limb": a["limb"], "target": a["target"], "native_intervals": a["native_action_intervals"],
                    "atomic_rejection": a["atomic_rejection"], "native_continuity": a["native_continuity"],
                    "clock_and_count": a["clock_and_count"], "same_owned_session": a["same_owned_session"],
                    "observation_space_contains": a["observation_space_contains"],
                    "selected_candidate": (a.get("candidate_selection") or {}).get("selected_name"),
                    "foot_preflight": (a.get("move") or {}).get("preflight"),
                    "foot_support_admission": (a.get("move") or {}).get("support_admission"),
                    "diagnosis": diagnose_action(a)} for a in native["actions"]]
        summary["runs"].append({"name": name, "evidence_json": str(path.relative_to(ROOT)),
            "evidence_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "profile": native["profile"], "status": native["status"], "goal_reached": native.get("goal_reached"),
            "source_valid": native["source_valid"], "source_time_s": native["source_info"]["native_time_s"],
            "source_readiness": native["source_info"]["readiness"], "source_fatigue": native["source_fatigue"],
            "source_feet": {l: foot_measurements(f, l.lower()) for l, f in
                            native["source_info"]["native_state"]["foot_states"].items()},
            "compiled_rom_rad": facts["compiled_rom_rad"], "climber_mass_kg": facts["climber_mass_kg"],
            "compiled_model_matches_collected": recompiled, "same_humanoid_mechanics": parity,
            "fixture_comparison": {k: v for k, v in native["stage53_fixture_comparison"].items()
                                   if k != "same_humanoid_mechanics"},
            "warnings": native["warnings"], "no_external_forces": native["no_external_forces"],
            "no_root_actuation": native["no_root_actuation"], "model_unchanged": native["model_unchanged"],
            "final_fatigue": native["final_fatigue"], "actions": actions})
    summary["stage53_native"] = collected["stage53_native"]
    summary["source_hashes_stable_during_summary"] = source_hashes() == hashes
    summary["current_diagnostic_source_hashes"] = hashes
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="Declarations only; no fixture/native execution")
    parser.add_argument("--archive-only", action="store_true", help="Read-only saved measurements; no new episodes")
    parser.add_argument("--summarize", action="store_true", help="Verify/meter existing native records; NO new dynamics")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/stage6b1-morphology")
    args = parser.parse_args(argv)
    if args.summarize:
        output = args.output.resolve()
        destination = output / "diagnostic_summary.json"
        if (output.parent != ROOT / "outputs" or not output.name.startswith("stage6b1-morphology")
                or not (output / "report.json").is_file() or destination.exists() or destination.is_symlink()):
            parser.error("Summarize requires existing local native records and a NEW diagnostic_summary.json")
        summary = summarize_saved_native(output)
        destination.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        print(json.dumps({k: v for k, v in summary.items() if k not in ("runs", "current_diagnostic_source_hashes")},
                         indent=2, allow_nan=False))
        for run in summary["runs"]:
            print(json.dumps({"name": run["name"], "compiled_model_matches_collected": run["compiled_model_matches_collected"],
                              "same_humanoid_mechanics": run["same_humanoid_mechanics"],
                              "candidates": [a["diagnosis"].get("candidates") for a in run["actions"]]}), flush=True)
        return 0 if (summary["native_physics_and_controller_sources_current"]
                     and summary["source_hashes_stable_during_summary"]
                     and all(r["compiled_model_matches_collected"] and all(r["same_humanoid_mechanics"].values())
                             for r in summary["runs"])) else 1
    profiles = diagnostic_profiles()
    hashes = source_hashes()
    report = {"scope": SCOPE, "profiles": {name: p.to_dict() for name, p in profiles.items()},
              "stage53_profile": study_profiles()["longer"].to_dict(), "dt_s": .002,
              "thresholds": {"min_foot_load_N": MIN_FOOT_LOAD, "max_slip_speed_m_s": MAX_SLIP_SPEED,
                             "min_normal_alignment": MIN_NORMAL_ALIGNMENT, "force_tolerance_N": FORCE_TOLERANCE},
              "source_hashes_start": hashes, "training_ready": False, "training_started": False,
              "profile_scope": "Long/short limb dimensions exactly match study_profiles(); B0 recovery .1 vs Stage5.3 .05. "
                               "Both use fatigue .01, capacity 850 N and Q=1; no inactive cap or physics retuning."}
    if args.plan:
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0
    output = args.output.resolve()
    if (ROOT != Path("/home/yuchan/Desktop/project/boulder_prototype-stage6")
            or output.exists() and (not output.is_dir() or any(output.iterdir()))
            or output.parent != ROOT / "outputs"
            or not output.name.startswith("stage6b1-morphology") or not output.parent.is_dir()):
        parser.error("Use a new or empty stage6b1-morphology* directory in the authorized worktree's existing outputs")
    output.mkdir(exist_ok=True)
    report["archived_comparison"] = archive_comparison()
    report["runs"] = []
    if not args.archive_only:
        for name, profile in profiles.items():
            if source_hashes() != hashes:
                break
            print(f"[NATIVE] {name}: fresh stock RL source and route A", flush=True)
            run = run_rl_diagnosis(profile)
            run["source_hashes_stable"] = source_hashes() == hashes
            (output / f"{name}_rl_A.json").write_text(json.dumps(run, indent=2, allow_nan=False) + "\n")
            report["runs"].append({k: run.get(k) for k in
                ("profile", "status", "source_valid", "goal_reached", "source_hashes_stable", "wall_time_s")} | {
                "diagnoses": [a["diagnosis"] for a in run["actions"]]})
            print(f"[RESULT] {name}: {run['status']}; goal={run.get('goal_reached')}", flush=True)
            for action in run["actions"]:
                measured = action["diagnosis"]
                print(json.dumps({"limb": action["limb"], "classification": measured["classification"],
                                  "native_steps": action["native_action_intervals"],
                                  "phase": measured.get("phase"), "force_epoch": measured.get("force_epoch"),
                                  "time_s": measured.get("guard_native_time_s"),
                                  "feet": measured.get("feet"), "candidates": measured.get("candidates")}), flush=True)
        if source_hashes() == hashes:
            print("[NATIVE] longer: ONE stock Stage5.3 fast sequence", flush=True)
            start = time.perf_counter()
            native = run_ascending_sequence(study_profiles()["longer"], .002, timing="fast", keep_samples=False)
            saved = _evidence_value(native)
            saved.update(source_hashes_stable=source_hashes() == hashes, wall_time_s=time.perf_counter() - start,
                         kind="FRESH_NATIVE_STAGE53_SEQUENCE")
            (output / "longer_stage53_fast_2ms.json").write_text(json.dumps(saved, allow_nan=False) + "\n")
            report["stage53_native"] = {k: saved[k] for k in
                ("status", "success", "completed_moves", "failed_index", "source_hashes_stable", "wall_time_s")}
            report["stage53_native"]["actual_root_net_vertical_gain_m"] = (
                saved["final_state"]["root_pos"][2] - saved["initial_state"]["root_pos"][2])
    report.update(source_hashes_end=source_hashes(), source_hashes_stable=source_hashes() == hashes,
                  native_diagnosis_complete=not args.archive_only and len(report["runs"]) == 3
                      and "stage53_native" in report and source_hashes() == hashes)
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(output), "source_hashes_stable": report["source_hashes_stable"],
                      "native_diagnosis_complete": report["native_diagnosis_complete"],
                      "stage53_native": report.get("stage53_native"), "training_ready": False}, indent=2))
    return 0 if report["source_hashes_stable"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
