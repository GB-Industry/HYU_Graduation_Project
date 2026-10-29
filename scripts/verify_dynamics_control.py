#!/usr/bin/env python3
"""Bounded non-stepping controller verification on existing native observations."""
from pathlib import Path
import argparse
import json
import time

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "outputs/macro1-contact-control-qualification-plan-v1"


def recorded_case(name="LF-contact-1ms", native=NATIVE, warmstart=False):
    """Read-only observation facade; no episode/reset/attachment/fatigue initialization."""
    import mujoco
    if "mj_step" not in getattr(mujoco, "_nonphysical_entries", {}):
        raise RuntimeError("Install nonphysical guards before reading controller fixtures")
    from types import SimpleNamespace
    from boulder_v1.grasp import GraspManager, GraspAttachment
    from boulder_v1.mjcf_builder import get_grasp_equality_name
    from boulder_v1.schema import Limb
    from boulder_v1.support import FootSupportSensor
    from scripts.functional_climbing_support import read_json, build_exact_fixture

    record = read_json(Path(native) / "jobs" / name / "functional-evidence.json")
    bundle = build_exact_fixture(record["job"])
    if bundle.inputs["model_xml_sha256"] != record["fixture_inputs"]["model_xml_sha256"]:
        raise ValueError("Historical physical model changed")
    raw = record["moves"][0]["underlying_result"]
    terminal, state = raw["terminal_observation"], raw["final_reference_state"]
    data = mujoco.MjData(bundle.model)
    for key in ("qpos", "qvel", "ctrl", "eq_active"):
        getattr(data, key)[:] = terminal[key]
    data.time = terminal["time_s"]
    if warmstart:
        import numpy as np
        full = record["moves"][0].get("final_integration_state")
        if full is None:
            raise ValueError("Exact final integration/warmstart state is absent")
        mujoco.mj_setState(bundle.model, data, np.asarray(full), mujoco.mjtState.mjSTATE_INTEGRATION)
    attachments = {}
    for limb in (Limb.LEFT_HAND, Limb.RIGHT_HAND):
        hold = terminal["hands"][limb.value]["region_id"]
        eq = bundle.model.equality(get_grasp_equality_name(limb, hold)).id
        if not data.eq_active[eq]:
            raise ValueError("Recorded hand activation/identity differs")
        attachments[limb] = GraspAttachment(limb, bundle.scene.region(hold), eq, bundle.model.equality(eq).name)
    capacities = {l: terminal["hands"][l.value]["capacity"] for l in attachments}
    manager = SimpleNamespace(scene=bundle.scene, _mujoco=mujoco,
        active_attachments=lambda: dict(attachments), capacities=capacities)
    def bound(model, candidate, scene):
        if model is not bundle.model or candidate is not data or scene is not bundle.scene:
            raise ValueError("Foreign recorded observation facade")
    manager.require_session = bound
    manager._reaction = lambda limb, candidate: GraspManager._reaction(manager, limb, candidate)
    manager.grip_capacity = lambda limb, region: capacities[limb]
    def snapshot():
        feet = FootSupportSensor().measure(bundle.model, data, bundle.scene)
        configuration = {l: a.region.id for l, a in attachments.items()}
        configuration.update({l: f.primary_region for l, f in feet.items() if f.supporting})
        return SimpleNamespace(configuration=configuration, feet=feet)
    manager.contact_snapshot = snapshot
    return bundle, data, manager, record, state


def recorded_flight_plan(bundle, data, record, state):
    from boulder_v1.foot_planning import FootPathSpec, plan_foot_path
    from boulder_v1.contact_reference import ContactContinuationSpec
    from boulder_v1.contact_geometry import Frame, canonical_geometry
    from boulder_v1.geometry_preflight import contact_pairs
    from boulder_v1.schema import Limb
    from boulder_v1.whole_body_control import nominal_world_seed
    terminal = record["moves"][0]["underlying_result"]["terminal_observation"]
    moving, hold = record["job"]["moves"][0]
    moving = Limb(moving)
    desired = {Limb(l): Frame(tuple(v["position"]), tuple(map(tuple, v["rotation"]))) for l, v in state["task_frames"].items()}
    seed = nominal_world_seed(bundle.model, terminal["q_ref"], data.qpos[:7], desired)
    contacts = {Limb(l): h for l, h in state["contact_ids"].items()}
    return plan_foot_path(bundle.model, seed, moving, desired[moving], canonical_geometry(bundle.scene.region(hold)).foot_frame,
        FootPathSpec(**record["job"]["foot_path"]), dt=float(bundle.model.opt.timestep), initial_velocity=terminal["qd_ref"],
        measured_qpos=seed, allowed_pairs=contact_pairs(bundle.model, {l:h for l,h in contacts.items() if l != moving}),
        source_pair=contact_pairs(bundle.model, {moving:contacts[moving]})[0], target_pair=contact_pairs(bundle.model, {moving:hold})[0],
        reference_continuation=ContactContinuationSpec(**record["job"]["reference_continuation"]),
        reference_world_velocity=state["task_twists"][moving.value])


def verify(name, budget, *, native=NATIVE, terminal_only=False, soft_force=False, body_transfer=False, solver_numerics=False, foot_plan=False):
    import numpy as np
    from boulder_v1.contact_geometry import Frame
    from boulder_v1.schema import Limb
    from boulder_v1.static_state import _integration_state
    from boulder_v1.whole_body_control import solve_whole_body, DynamicsSpec, support_transfer_guide, nominal_world_seed

    bundle, data, manager, record, state = recorded_case(name, native, warmstart=terminal_only or solver_numerics)
    terminal = record["moves"][0]["underlying_result"]["terminal_observation"]
    rejected = (terminal.get("path_tracking") or {}).get("rejected_proposal") or {}
    supplied = rejected.get("metadata") or {}
    source_frames = supplied.get("controller_targets", state["anchors"]) if terminal_only else state["anchors"]
    frames = {Limb(l): Frame(tuple(v["position"]), tuple(map(tuple, v["rotation"]))) for l, v in source_frames.items()}
    previous_frames = {Limb(l): Frame(tuple(v["position"]), tuple(map(tuple, v["rotation"])))
        for l, v in state.get("task_frames", {}).items()}
    plan = recorded_flight_plan(bundle, data, record, state) if foot_plan else None
    results = []
    # Independent saved observations, not a rollout or adoption of QP predictions.
    with np.load(Path(native) / "jobs" / name / "trajectory.npz", allow_pickle=False) as archive:
        selected = [] if terminal_only else np.flatnonzero(archive["time_s"] >= 2. - 1e-10)[::5].tolist()
        if len(archive["time_s"]) - 1 not in selected:
            selected.append(len(archive["time_s"]) - 1)
        for i in selected:
            budget.check()
            for key in ("qpos", "qvel", "ctrl", "eq_active"):
                getattr(data, key)[:] = archive[key][i]
            data.time = float(archive["time_s"][i])
            before = _integration_state(bundle.model, data).tobytes()
            remaining = None if terminal_only else max(bundle.model.opt.timestep, 3. - data.time)
            intent = terminal.get("load_intent") or {}
            options = {}
            if terminal_only and intent and terminal["phase"] == "UNLOAD":
                options.update(moving=Limb(record["job"]["moves"][0][0]),
                    moving_weight=intent["moving_weight"], moving_normal_force_N=intent["moving_normal_force_target_N"],
                    moving_support_required=not soft_force or intent["moving_weight"] > .05,
                    previous_frames=previous_frames, spec=DynamicsSpec(force_schedule_hard=not soft_force),
                    root_velocity_target=supplied.get("dynamics", {}).get("root_velocity_target"),
                    root_acceleration_target=supplied.get("dynamics", {}).get("root_acceleration_target"))
            qguide, qrate = terminal["q_ref"], terminal["qd_ref"] if terminal_only else np.zeros(bundle.model.nv)
            if terminal_only and terminal["phase"] == "LIFT":
                from boulder_v1.reference_control import next_motor_bounds, validate_motor_knot
                if plan is None or not plan.feasible:
                    raise ValueError("LIFT reproduction requires its feasible nominal flight plan")
                dt = float(bundle.model.opt.timestep)
                qi = bundle.model.jnt_qposadr[bundle.model.actuator_trnid[:, 0]]
                lo, hi = next_motor_bounds(bundle.model, qguide, qrate, dt)
                q = np.array(qguide)
                q[qi] = np.clip(np.asarray(plan.bridge_qpos[0])[qi], lo, hi)
                _, qguide, qrate = validate_motor_knot(bundle.model, q, qguide, qrate, dt)
                options.update(moving=Limb(record["job"]["moves"][0][0]), previous_frames=previous_frames,
                    spec=DynamicsSpec(**record["job"]["dynamics"]))
                from boulder_v1.geometry_preflight import contact_pairs
                initial_contacts = {Limb(l): h for l, h in record["moves"][0]["underlying_result"]["initial_contacts"].items()}
                options["allowed_pairs"] = contact_pairs(bundle.model, initial_contacts)
            proposal = solve_whole_body(bundle.model, data, manager, frames, supplied.get("root_target", state["anchor_root_qpos"]),
                qguide, qrate, remaining_s=remaining, **options)
            if _integration_state(bundle.model, data).tobytes() != before:
                raise ValueError("Controller query modified a recorded observation")
            results.append(dict(row=i, time_s=data.time, feasible=proposal.feasible, reason=proposal.reason,
                metadata=dict(proposal.metadata)))
    flight = None
    if foot_plan:
        flight = dict(feasible=plan.feasible, reason=plan.reason, classification=plan.classification,
            bridge_knots=len(plan.bridge_qpos), scope="Nominal task program only; accepted motor guide and native measured state are not replaced")
    numerics = None
    if solver_numerics:
        import copy
        import mujoco
        torque = proposal.torques_Nm or proposal.metadata.get("candidate_torque_diagnostics_Nm")
        if torque is None:
            raise ValueError("No diagnostic candidate to compare")
        numerics = []
        for label, cold, tolerance in (("original_warm", False, None), ("original_cold", True, None),
                                        ("original_refined_same_settings", False, None),
                                        ("zero_tolerance_diagnostic_copy", False, 0.)):
            model = copy.copy(bundle.model)
            if tolerance is not None:
                model.opt.tolerance = tolerance
            candidate = mujoco.MjData(model)
            mujoco.mj_copyData(candidate, model, data)
            if cold:
                candidate.qacc_warmstart[:] = 0.
            candidate.ctrl[:] = np.asarray(torque) / model.actuator_gear[:, 0]
            mujoco.mj_forward(model, candidate)
            if label == "original_refined_same_settings":
                candidate.qacc_warmstart[:] = candidate.qacc
                mujoco.mj_forward(model, candidate)
            mass = np.empty((model.nv, model.nv))
            mujoco.mj_fullM(model, candidate, mass)
            native_product = np.empty(model.nv)
            mujoco.mj_mulM(model, candidate, native_product, candidate.qacc)
            residual = native_product - candidate.qfrc_smooth - candidate.qfrc_constraint
            correction = np.linalg.solve(mass, residual)
            niter = int(candidate.solver_niter[0])
            stats = []
            for i in range(niter):
                stat = candidate.solver[i]
                stats.append(dict(gradient=float(stat.gradient), improvement=float(stat.improvement),
                    lineslope=float(stat.lineslope)))
            mujoco.mj_compareFwdInv(model, candidate)
            numerics.append(dict(case=label, tolerance=float(model.opt.tolerance), meaninertia=float(model.stat.meaninertia),
                native_solver_iterations=niter, native_solver_stats=stats, force_residual=tuple(residual),
                dense_native_product_difference=float(np.max(np.abs(mass @ candidate.qacc - native_product))),
                residual_inf=float(np.max(np.abs(residual))), normalized_gradient=float(np.linalg.norm(residual)/(model.nv*model.stat.meaninertia)),
                acceleration_discrepancy=tuple(correction), acceleration_discrepancy_inf=float(np.max(np.abs(correction))),
                solver_fwdinv=tuple(candidate.solver_fwdinv), qacc=tuple(candidate.qacc),
                constraint_force=tuple(candidate.qfrc_constraint), physical_model_changed=False,
                diagnostic_numerics_changed=tolerance is not None))
    body_geometry = None
    if body_transfer:
        from boulder_v1.geometry_preflight import inspect_pose_geometry, contact_pairs
        moving = Limb(record["job"]["moves"][0][0])
        guide = support_transfer_guide(bundle.model, data, manager, moving, (tuple(state["anchor_root_qpos"]),),
            bundle.model.opt.timestep, 2., .5)
        contact_ids = {Limb(l): h for l, h in record["moves"][0]["underlying_result"]["initial_contacts"].items()}
        seed, rows = np.asarray(terminal["q_ref"]), []
        for i in np.linspace(0, len(guide.roots) - 1, 9, dtype=int):
            budget.check()
            seed = nominal_world_seed(bundle.model, seed, guide.roots[i], frames)
            checked = inspect_pose_geometry(bundle.model, seed, contact_pairs(bundle.model, contact_ids))
            rows.append(dict(index=int(i), feasible=checked.feasible, classification=checked.classification,
                root=guide.roots[i], failure=None if checked.feasible else checked.to_dict()))
        body_geometry = dict(all_clear=all(row["feasible"] for row in rows), samples=rows,
            scope="Sparse geometric body-intent poses only, not dynamics or actual trajectory")
    return dict(case=name, independent_observations=results, all_admitted=all(r["feasible"] for r in results),
        body_transfer_geometry=body_geometry,
        solver_numerics=numerics,
        nominal_flight_plan=flight,
        scope="Saved qpos/qvel/ctrl/equalities; terminal posture guide and capacities held for ablation; zero warmstart, not literal native-force replay or accepted reference stream",
        native_steps=0, native_episodes=0, physical_success=False)


def optimizer_ablation(name, budget, native):
    import numpy as np
    from dataclasses import replace
    from boulder_v1.contact_geometry import Frame
    from boulder_v1.geometry_preflight import contact_pairs
    from boulder_v1.schema import Limb
    from boulder_v1.static_state import _integration_state
    from boulder_v1.whole_body_control import DynamicsSpec, solve_whole_body

    bundle, data, manager, record, state = recorded_case(name, native, warmstart=True)
    raw = record["moves"][0]["underlying_result"]
    terminal = raw["terminal_observation"]
    supplied = terminal["path_tracking"]["rejected_proposal"]["metadata"]
    frames = {Limb(l): Frame(tuple(v["position"]), tuple(map(tuple, v["rotation"])))
        for l, v in supplied["controller_targets"].items()}
    previous = {Limb(l): Frame(tuple(v["position"]), tuple(map(tuple, v["rotation"])))
        for l, v in state["task_frames"].items()}
    moving = Limb(record["job"]["moves"][0][0])
    contacts = {Limb(l): h for l, h in raw["initial_contacts"].items() if not raw["released"] or Limb(l) != moving}
    spec = DynamicsSpec(**record["job"]["dynamics"])
    before = _integration_state(bundle.model, data).tobytes()
    rows = []
    for label, changes in (("original", {}), ("wider_trust", dict(trust_fraction=1.)),
            ("smaller_probe", dict(linearization_step_Nm=.005)),
            ("wider_trust_smaller_probe", dict(trust_fraction=1., linearization_step_Nm=.005)),
            ("larger_probe", dict(linearization_step_Nm=.5))):
        budget.check()
        proposal = solve_whole_body(bundle.model, data, manager, frames, supplied["root_target"],
            terminal["q_ref"], terminal["qd_ref"], previous_frames=previous, moving=moving,
            allowed_pairs=contact_pairs(bundle.model, contacts), spec=replace(spec, **changes))
        rows.append(dict(variant=label, changes=changes, feasible=proposal.feasible, reason=proposal.reason,
            metadata=dict(proposal.metadata), torque_Nm=proposal.torques_Nm))
        if before != _integration_state(bundle.model, data).tobytes():
            raise ValueError("Optimizer ablation changed its recorded observation")
    return dict(case=name, variants=rows, all_admitted=all(row["feasible"] for row in rows),
        independent_observations=rows, native_steps=0, native_episodes=0, physical_success=False,
        scope="Exact saved integration/warmstart and rejected world tasks; last accepted posture guide held, not literal next-guide replay or physical continuation")


def qp_constraint_ablation(name, budget, native):
    import numpy as np
    from scripts.validate_functional_climbing import read_receipt
    from boulder_v1.whole_body_control import solve_qp
    record = read_receipt(Path(native) / "jobs" / name / "worker-result.json")["result"]
    problem = record["moves"][0]["terminal_observation"]["path_tracking"]["rejected_proposal"]["metadata"]["dynamics"]["qp_failure_diagnostics"]
    matrix, target, a, b = (np.asarray(problem[k]) for k in ("matrix", "target", "inequalities", "bounds"))
    if a.shape != (450, 25):
        raise ValueError("This diagnostic's explicitly verified constraint layout requires the saved 450-row LF boundary problem")
    hinge_braking = {50 + 6 * i + j for i in range(25) for j in (2, 3)}
    variants = (("original", set()), ("without_braking_heuristics", hinge_braking | set(range(200, 216))),
        ("without_slip_predictors", set(range(226, 434))),
        ("without_moving_virtual_patch", set(range(242, 306))),
        ("without_moving_force_constraints", set(range(216, 221))),
        ("without_motor_bounds", set(range(50))), ("without_stance_gap_predictor", set(range(434, 450))))
    results = []
    for label, removed in variants:
        budget.check()
        keep = np.array([i not in removed for i in range(len(a))])
        try:
            x, info = solve_qp(matrix, target, a[keep], b[keep])
            result = dict(algebra_admitted=True, qp=info,
                original_inequality_violation=float(np.max(a @ x - b, initial=0.)), normalized_motor_peak=float(np.max(np.abs(x))))
        except (ValueError, np.linalg.LinAlgError) as error:
            result = dict(algebra_admitted=False, reason=str(error))
        results.append(dict(variant=label, removed_rows=sorted(removed), **result))
    return dict(case=name, independent_observations=results, all_admitted=False,
        scope="Saved linear QP algebra only, inferred construction order checked against 450 rows; REMOVED PHYSICAL CONSTRAINTS ARE DIAGNOSTIC ONLY, never commands or native feasibility",
        native_steps=0, native_episodes=0, physical_success=False)


def audit_native_evidence(root, preserved, budget):
    from scripts import validate_functional_climbing as campaign
    ledger = campaign.read_receipt(root / "ledger.json")
    for old, expected in ledger["previous_native_inventories"].items():
        if preserved[old] != expected:
            raise ValueError("Historical native inventory changed: " + old)
    records = [r for r in ledger["validations"] if r["kind"] == "native_campaign"]
    accounted = sum(r["native_spent"] for r in records)
    known = sum(r["evidence"]["known_local_attempts"] for r in records)
    rows, spent, unsealed = [], 0, []
    for path in sorted((root / "campaigns").iterdir()):
        budget.check()
        if not path.is_dir():
            continue
        execution = campaign.read_receipt(path / "execution.json")
        sealed = execution["state"] == "sealed"
        if sealed:
            campaign.verify_seal(path, execution)
        else:
            matching = [r for r in records if r["evidence"]["campaign"] == str(path)]
            if (execution["state"] != "failed_closed" or not matching
                    or any(r["status"] != "uncertain_or_failed_closed" or r["native_spent"] <= 0
                        or any(w["state"] in ("reserved", "running") for w in r["workers"]) for r in matching)):
                raise ValueError("Unreconciled native campaign: " + str(path))
            if campaign.file_sha(path / "execution.json") != matching[-1]["evidence"]["local_ledger_sha256"]:
                raise ValueError("Failed campaign changed after conservative accounting")
            unsealed.append(str(path))
        spent += len(execution["attempts"])
        jobs = []
        for name in execution["attempts"]:
            result = campaign.read_receipt(path / "jobs" / name / "worker-result.json")["result"]
            jobs.append(dict(job=name, complete=result["complete"], physical_success=result["physical_success"],
                qualification_passed=result["qualification_passed"], native_steps=result["native_steps"],
                fatigue_updates=result["fatigue_updates"], status=result["status"],
                raw_native_step_wall_s=sum(p["wall_s"] for p in result["performance"]["native_step_timing"]["phases"].values()),
                physical_metrics={phase: {k: result["physical_metrics"].get(phase, {}).get(k) for k in
                    ("native_intervals", "root_linear_speed_max_m_s", "root_angular_speed_max_rad_s", "hinge_speed_max_rad_s",
                     "motor_violation_max_Nm", "rom_violation_max_rad", "root_actuation_max_abs", "external_force_max_abs", "warning_count_max", "clock_errors")}
                    for phase in ("source", "actions")},
                moves=[{k: move.get(k) for k in ("moving_limb", "status", "success", "reason", "steps", "release_time_s", "capture_time_s", "load_complete_time_s", "readiness_time_s")}
                    for move in result["moves"]]))
        rows.append(dict(campaign=str(path), state=execution["state"], verified_seal=sealed,
            errors=execution.get("errors", []), inventory=preserved[str(path)], jobs=jobs,
            videos=[str(path / relative) for relative in preserved[str(path)]["files_sha256"] if relative.endswith(".mp4")]))
    if spent != known or accounted != ledger["native_spent"] or ledger["native_reserved"] or accounted < known:
        raise ValueError("Known/conservative native spend differs from persistent macro accounting")
    return dict(case="all_sealed_native_evidence", all_admitted=False, independent_observations=rows,
        macro_snapshot={k: ledger[k] for k in ("limits", "native_spent", "native_reserved", "expensive_worker_seconds", "peak_process_tree_rss_bytes", "authorization_sha256")},
        all_original_inventories_preserved=True, all_child_seals_verified=not unsealed,
        all_available_child_seals_verified=True, unsealed_campaigns=unsealed,
        known_native_dispatches=known, conservative_unconfirmed_reservations=accounted - known,
        scope="Independent read-only seal/inventory/outcome audit, not new simulation or reinterpretation of historical qualification",
        native_steps=0, native_episodes=0, physical_success=False)


def preflight_observation(name, budget, native):
    from scripts.validate_functional_climbing import read_receipt
    from scripts.functional_climbing_support import preflight_job
    manifest = read_receipt(Path(native) / "manifest.json")
    job = next(job for job in manifest["config"]["jobs"] if job["id"] == name)
    receipt = preflight_job(job, baseline_only=False, controller_source_sha256=manifest["controller_source_sha256"], budget=budget)
    return dict(case=name, all_admitted=receipt.get("native_dispatch_ready") is True,
        independent_observations=[receipt], scope="Guarded preflight diagnosis only; no worker retry, simulation or native reservation refund",
        native_steps=0, native_episodes=0, physical_success=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--campaign", type=Path, default=NATIVE)
    parser.add_argument("--jobs", nargs="+", default=["LF-contact-1ms", "RF-contact-1ms"])
    parser.add_argument("--terminal-only", action="store_true")
    parser.add_argument("--soft-force", action="store_true")
    parser.add_argument("--body-transfer", action="store_true")
    parser.add_argument("--solver-numerics", action="store_true")
    parser.add_argument("--foot-plan", action="store_true")
    parser.add_argument("--optimizer-ablation", action="store_true")
    parser.add_argument("--qp-constraint-ablation", action="store_true")
    parser.add_argument("--audit-native-evidence", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    from scripts.run_reliability_tests import runtime_identity, install_guards, install_io_fence, guard_child_processes, source_hashes
    runtime = runtime_identity()
    guards = install_guards()
    install_io_fence(guards)
    guard_child_processes(guards)
    from scripts.assess_contact_formulation import PROTECTED
    from scripts.preflight_functional_architecture import checked_output, inventory
    from scripts.functional_climbing_support import ResourceBudget, write_json
    selected = (tuple(p.absolute() for p in sorted((args.campaign / "campaigns").iterdir()) if p.is_dir())
        if args.audit_native_evidence else (args.campaign.absolute(),))
    protected = tuple(dict.fromkeys((*PROTECTED, *selected)))
    for path in protected:
        install_io_fence(guards, path)
    output = checked_output(args.output)
    output.mkdir(exist_ok=False)
    sources = source_hashes()
    preserved = {str(p): inventory(p) for p in protected}
    write_json(output / "inputs.json", dict(runtime=runtime, sources=sources, protected=preserved))
    errors, results = [], []
    started = time.monotonic()
    with ResourceBudget(wall_s=600., rss_gib=2.) as budget:
        try:
            for name in (() if args.audit_native_evidence else args.jobs):
                results.append(preflight_observation(name, budget, args.campaign) if args.preflight_only else
                    qp_constraint_ablation(name, budget, args.campaign) if args.qp_constraint_ablation else
                    optimizer_ablation(name, budget, args.campaign) if args.optimizer_ablation else
                    verify(name, budget, native=args.campaign, terminal_only=args.terminal_only,
                    soft_force=args.soft_force, body_transfer=args.body_transfer, solver_numerics=args.solver_numerics, foot_plan=args.foot_plan))
            if args.audit_native_evidence:
                results.append(audit_native_evidence(args.campaign.absolute(), preserved, budget))
        except BaseException as error:
            errors.append(f"{type(error).__name__}: {error}")
    if sources != source_hashes() or any(inventory(p) != preserved[str(p)] for p in protected) or guards.violations or budget.exceeded:
        errors.append("Source/preservation/guard/resource failure")
    complete = not errors and len(results) == (1 if args.audit_native_evidence else len(args.jobs))
    write_json(output / "report.json", dict(complete=complete, results=results, errors=errors,
        all_instantaneous_commands_admitted=complete and all(r["all_admitted"] for r in results),
        wall_s=time.monotonic() - started, resources=budget.metrics(), guard_violations=guards.violations,
        native_steps=0, native_episodes=0, physical_success=False, future_contact_or_stability_certified=False))
    print(json.dumps(dict(complete=complete, errors=errors, cases=[dict(case=r["case"], admitted=r["all_admitted"],
        observations=len(r["independent_observations"])) for r in results])))
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
