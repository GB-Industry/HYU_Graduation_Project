#!/usr/bin/env python3
"""Non-stepping endpoint formulation assessment, NOT a controller or qualification."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / "outputs/macro1-contact-control-qualification-plan-v1"
PROTECTED = (CAMPAIGN, ROOT / "outputs/functional-macro1-alignment-native-v1",
    ROOT / "outputs/functional-macro1-continuation-native-v1", ROOT / "outputs/functional-qualification-plan-v1")


def _guards():
    import mujoco
    entries = getattr(mujoco, "_nonphysical_entries", {})
    if "mj_step" not in entries or mujoco.mj_step is not entries["mj_step"][0]:
        raise RuntimeError("Install nonphysical guards before application imports")


def position_box_bound(model, measured, q_ref, qd_ref, task, *, dt, remaining_s):
    """Directional FK lower bound over the WHOLE original reachable motor box.

    For rigid scalar hinges, along a joint-box chord, ||p''|| <= L*(sum|dq|)^2.
    L conservatively sums fixed body/site offsets and twice hinge pivot offsets.
    Rotation matrices have operator norm one. The root is fixed at this INPUT
    measurement; this is not a dynamic or global motion-impossibility claim.
    """
    _guards()
    import mujoco
    import numpy as np
    from boulder_v1.reference_control import next_motor_bounds

    qi = model.jnt_qposadr[model.actuator_trnid[:, 0]]
    vi = model.jnt_dofadr[model.actuator_trnid[:, 0]]
    lower, upper = next_motor_bounds(model, q_ref, qd_ref, dt, remaining_s=remaining_s)
    scratch = mujoco.MjData(model)
    scratch.eq_active[:] = False
    scratch.qpos[:] = q_ref
    scratch.qpos[:7] = measured[:7]
    mujoco.mj_kinematics(model, scratch)
    mujoco.mj_comPos(model, scratch)
    site = model.site(task.limb.value.lower() + "_site")
    delta = scratch.site(site.id).xpos - task.frame.position
    norm = float(np.linalg.norm(delta))
    direction = delta / norm if norm else np.array((1., 0., 0.))
    jac = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, scratch, jac, None, site.id)
    gradient = direction @ jac[:, vi]
    lo, hi = lower - np.asarray(q_ref)[qi], upper - np.asarray(q_ref)[qi]
    linear_minimum = float(direction @ delta + gradient @ np.where(gradient >= 0., lo, hi))
    bodies, body = [], int(site.bodyid[0])
    while body:
        bodies.append(body)
        body = int(model.body_parentid[body])
    hinges = [j for j in range(model.njnt) if model.jnt_bodyid[j] in bodies
              and model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    length = (sum(float(np.linalg.norm(model.body_pos[b])) for b in bodies)
              + 2. * sum(float(np.linalg.norm(model.jnt_pos[j])) for j in hinges)
              + float(np.linalg.norm(site.pos)))
    active = np.isin(model.actuator_trnid[:, 0], hinges)
    angular_chord = float(np.maximum(np.abs(lo[active]), np.abs(hi[active])).sum())
    remainder = .5 * length * angular_chord ** 2
    numerical_buffer = 1e-10
    bound = linear_minimum - remainder - numerical_buffer
    return dict(current_error_m=norm, direction_world=direction, gradient=gradient,
        lower_motor_delta_rad=lo, upper_motor_delta_rad=hi, linear_minimum_m=linear_minimum,
        fixed_offset_length_bound_m=length, maximum_ancestor_angle_chord_rad=angular_chord,
        curvature_remainder_m=remainder, numerical_buffer_m=numerical_buffer,
        nonlinear_projection_lower_bound_m=bound, original_position_limit_m=task.position_limit_m,
        certified_no_position_knot=bool(bound > task.position_limit_m),
        scope="Current measured-root, fixed next task, original motor/deadline box only; not global dynamics infeasibility")


def braking_witness(model, scene, profile, terminal, horizon_s):
    """Instantaneous inverse-dynamics witness, never rollout or torque application."""
    _guards()
    import mujoco
    import numpy as np
    from boulder_v1.schema import Limb
    from boulder_v1.support_allocation import allocate_support_forces
    from scripts.preflight_physical_reliability import balance_problem, force_metrics, support_inputs

    if not np.isfinite(horizon_s) or horizon_s <= 0.:
        raise ValueError("Braking horizon must be finite and positive")
    contacts, points, capacities = support_inputs(terminal)
    data = mujoco.MjData(model)
    data.eq_active[:] = False
    data.qpos[:] = terminal["qpos"]
    data.qvel[:] = terminal["qvel"]
    mujoco.mj_forward(model, data)
    mass = np.empty((model.nv, model.nv))
    mujoco.mj_fullM(model, data, mass)
    rows, derivatives = [], []
    for limb in contacts:
        site = data.site(limb.value.lower() + "_site")
        jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        dp, dr = np.zeros_like(jp), np.zeros_like(jr)
        mujoco.mj_jacSite(model, data, jp, jr, site.id)
        mujoco.mj_jacDot(model, data, dp, dr, site.xpos, int(model.site_bodyid[site.id]))
        rows.append(np.vstack((jp, jr)) if limb.is_foot else jp)
        derivatives.append(np.vstack((dp, dr)) if limb.is_foot else dp)
    jac, jacdot = np.vstack(rows), np.vstack(derivatives)
    joints = model.actuator_trnid[:, 0]
    dofs = model.jnt_dofadr[joints]
    acceleration = np.zeros(model.nv)
    acceleration[:6] = -data.qvel[:6] / horizon_s
    target = -(jac @ data.qvel) / horizon_s
    rhs = target - jacdot @ data.qvel - jac[:, :6] @ acceleration[:6]
    acceleration[dofs] = np.linalg.lstsq(jac[:, dofs], rhs, rcond=1e-10)[0]
    residual = float(np.max(np.abs(jac @ acceleration + jacdot @ data.qvel - target)))
    max_acceleration = float(np.max(np.abs(acceleration[dofs])))
    result = dict(horizon_s=float(horizon_s), feasible=False, contact_acceleration_residual=residual,
        motor_acceleration_max_rad_s2=max_acceleration, qacc=acceleration,
        conservative_motor_acceleration_limit_rad_s2=2., native_verified=False,
        torque_applied=False, root_wrench_injected=False,
        scope="Instantaneous rigid-model braking with hypothetical forces; not compliant contact, stopping trajectory, stability or reference feasibility")
    if residual > 1e-8 or max_acceleration > 2.:
        result["reason"] = "This bounded acceleration construction is unresolved under the conservative 2 rad/s^2 bound"
        return result
    dynamic_bias = mass @ acceleration + data.qfrc_bias - data.qfrc_passive
    problem = balance_problem(model, scene, profile, data.qpos, contacts, points, capacities)
    problem["root_bias"] = dynamic_bias[:6]
    problem["motor_bias"] = dynamic_bias[dofs]
    try:
        force, diagnostics = allocate_support_forces(**problem)
    except ValueError as error:
        result["reason"] = str(error)
        return result
    metrics = force_metrics(problem, force)
    jacforce = np.zeros((model.nv, force.size))
    jacforce[:6] = problem["root"]
    jacforce[dofs] = problem["motor_rows"]
    torque = dynamic_bias - jacforce @ force
    actuator = np.zeros(model.nv)
    actuator[dofs] = torque[dofs]
    full_residual = mass @ acceleration + data.qfrc_bias - data.qfrc_passive - jacforce @ force - actuator
    result.update(feasible=bool(metrics["statically_admissible"] and np.max(np.abs(full_residual)) <= 1e-8),
        inverse_dynamics_residual=float(np.max(np.abs(full_residual))), forces_world_N=force.reshape(-1, 3),
        torques_Nm=torque[dofs], motor_utilization_max=metrics["motor_utilization_max"],
        motor_margin_min_Nm=metrics["motor_margin_min_Nm"], feet=metrics["feet"], hands=metrics["hands"],
        allocation_status=diagnostics["status"], contact_order=[l.value for l in sorted(contacts, key=lambda l: (l.is_hand, l.value))])
    return result


def assess_endpoint(record):
    _guards()
    import numpy as np
    from boulder_v1.contact_geometry import Frame
    from boulder_v1.reference_control import ReferenceTask, ProjectionWorkspace, project_reference
    from boulder_v1.schema import Limb
    from scripts.functional_climbing_support import build_exact_fixture

    bundle = build_exact_fixture(record["job"])
    if bundle.inputs["model_xml_sha256"] != record["fixture_inputs"]["model_xml_sha256"]:
        raise ValueError("Recorded physical model binding changed")
    raw = record["moves"][0]["underlying_result"]
    terminal = raw["terminal_observation"]
    state = raw["final_reference_state"]
    rejected = terminal["path_tracking"]["rejected_proposal"]["metadata"]
    remaining = rejected["projection"]["remaining_intervals"]
    dt = record["job"]["timestep"]
    index = state["continuation_index"] + 1
    plan = state["continuation_plan"]
    frames, envelopes = plan["task_frames"][index], plan["residual_envelopes"][index]
    tasks = []
    order = [r["limb"] for r in rejected["task_residuals"] if r["task_index"] % 2 == 0]
    frame = lambda v: Frame(tuple(v["position"]), tuple(map(tuple, v["rotation"])))
    for name in order:
        limb, envelope = Limb(name), envelopes[name]
        tasks.append(ReferenceTask(limb, frame(frames[name]), min(.00025, envelope["position_tracking_reserve_m"]),
                                   min(.001, envelope["rotation_tracking_reserve_rad"])))
        tasks.append(ReferenceTask(limb, frame(envelope["anchor"]), envelope["position_limit_m"],
            envelope["rotation_limit_rad"], normal_limit_m=envelope["normal_limit_m"], tangential_limit_m=envelope["tangential_limit_m"]))
    current, previous = np.asarray(terminal["qpos"]), np.asarray(terminal["q_ref"])
    rate = np.asarray(terminal["qd_ref"])
    workspace = ProjectionWorkspace(bundle.model)
    probes = []
    for name, root in (("recorded_root", current[:7]), ("previous_input_root", state["generation_root_qpos"])):
        measured = current.copy()
        measured[:7] = root
        projected = project_reference(bundle.model, measured, previous, rate, previous, tasks,
            dt=dt, remaining_s=remaining * dt, workspace=workspace, max_iterations=100)
        bound = position_box_bound(bundle.model, measured, previous, rate, tasks[0], dt=dt, remaining_s=remaining * dt)
        probes.append(dict(root_case=name, feasible=projected.feasible, reason=projected.reason,
            residuals=projected.residuals, metadata=dict(projected.metadata), bound=bound,
            scope="NONPHYSICAL input ablation; same motor/task/deadline constraints, no dynamics or issued command"))
    times = (remaining * dt, .1, .25, .5)
    return dict(job=record["job"]["id"], native_terminal_time_s=terminal["time_s"],
        accepted_command=state["continuation_index"], rejected_command=index, remaining_s=remaining * dt,
        reference_probes=probes, braking_witnesses=[braking_witness(bundle.model, bundle.scene, bundle.profile, terminal, t) for t in times],
        native_steps=0, native_episodes=0, physical_success=False, live_controller_changed=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    from scripts.run_reliability_tests import install_guards, install_io_fence, guard_child_processes, source_hashes, runtime_identity
    runtime = runtime_identity()
    guards = install_guards()
    for path in PROTECTED:
        install_io_fence(guards, path)
    guard_child_processes(guards)
    from scripts.functional_climbing_support import ResourceBudget, read_json, write_json, file_sha
    from scripts.preflight_functional_architecture import checked_output, inventory
    output = checked_output(args.output)
    if any(output.is_relative_to(p) for p in PROTECTED):
        raise ValueError("Closed evidence cannot contain new diagnostics")
    output.mkdir(exist_ok=False)
    sources, old = source_hashes(), {str(p): inventory(p) for p in PROTECTED}
    write_json(output / "inputs.json", dict(runtime=runtime, sources=sources, protected=old,
        scope="NONPHYSICAL counterfactual endpoint analysis; no controller refinement, integration or physical qualification"))
    results, errors = [], []
    started = time.monotonic()
    with ResourceBudget(wall_s=600., rss_gib=2.) as budget:
        try:
            for name in ("LF-contact-1ms", "RF-contact-1ms"):
                budget.check()
                path = CAMPAIGN / "jobs" / name / "functional-evidence.json"
                assessed = assess_endpoint(read_json(path))
                assessed["native_evidence_sha256"] = file_sha(path)
                results.append(assessed)
                write_json(output / (name + ".json"), assessed)
        except BaseException as error:
            errors.append(f"{type(error).__name__}: {error}")
    unchanged = all(inventory(p) == old[str(p)] for p in PROTECTED)
    if sources != source_hashes() or not unchanged or guards.violations or budget.exceeded:
        errors.append("Source/preservation/guard/resource failure")
    write_json(output / "report.json", dict(complete=not errors and len(results) == 2, results=results,
        errors=errors, wall_s=time.monotonic() - started, resources=budget.metrics(), guard_violations=guards.violations,
        sealed_evidence_unchanged=unchanged, sources_unchanged=sources == source_hashes(),
        native_steps=0, native_episodes=0, physical_success=False, scope="Endpoint feasibility witnesses only, not a live replacement controller"))
    print(json.dumps(dict(complete=not errors and len(results) == 2, errors=errors, wall_s=time.monotonic() - started)))
    return 0 if not errors and len(results) == 2 else 1


if __name__ == "__main__":
    raise SystemExit(main())
