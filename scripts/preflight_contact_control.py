#!/usr/bin/env python3
"""Guarded changing-root FULL reference protocols, never native episodes or approval."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CLOSED = (ROOT / "outputs/functional-qualification-plan-v1",
          ROOT / "outputs/functional-macro1-continuation-native-v1",
          ROOT / "outputs/functional-macro1-alignment-native-v1")


def recorded_boundary(side):
    from scripts.functional_climbing_support import file_sha, read_json

    directory = CLOSED[-1] / "jobs" / (side + "-bench-1ms")
    record = read_json(directory / "functional-evidence.json")
    initial = record["moves"][0]["underlying_result"]["reference_continuation"]["plans"][0]["metadata"]
    return dict(qpos=record["literal_after_source"]["qpos"], q_ref=initial["initial_q_ref"],
        qd_ref=initial["initial_qd_ref"], provenance=dict(path=str(directory.relative_to(ROOT)),
            evidence_sha256=file_sha(directory / "functional-evidence.json"),
            trajectory_sha256=file_sha(directory / "trajectory.npz"),
            interpretation="literal source; subsequent changing-root inputs are NOT native replay or motion predictions")), record


def changing_root(side, profile):
    import mujoco
    import numpy as np
    from scripts.functional_climbing_support import value

    boundary, record = recorded_boundary(side)
    data = np.load(CLOSED[-1] / "jobs" / (side + "-bench-1ms") / "trajectory.npz", allow_pickle=False)
    start = record["literal_after_source"]["time_s"]
    keep = data["time_s"] >= start - 1e-9
    times, roots = data["time_s"][keep] - start, data["qpos"][keep, :7].copy()
    times[0] = 0.
    end = float(times[-1])
    amplitude = dict(translation_m=.0003, rotation_rad=.0002, period_s=7.)

    def root_at(t):
        k = max(0, min(len(times) - 2, int(np.searchsorted(times, t, side="right")) - 1))
        fraction = float(np.clip((t - times[k]) / (times[k + 1] - times[k]), 0., 1.))
        root = roots[k].copy()
        root[:3] = (1. - fraction) * roots[k, :3] + fraction * roots[k + 1, :3]
        q1 = roots[k + 1, 3:].copy()
        if root[3:] @ q1 < 0.:
            q1 *= -1
        conjugate, relative, angular = root[3:].copy(), np.empty(4), np.empty(3)
        conjugate[1:] *= -1
        mujoco.mju_mulQuat(relative, conjugate, q1)
        mujoco.mju_quat2Vel(angular, relative, 1.)
        mujoco.mju_quatIntegrate(root[3:], angular, fraction)
        return root

    def motion(t, *, phase, capture_start_s=None):
        # Stop sections deliberately return to their entry root, C2 after the
        # declared 0.2 s transition. This is a conditional settled-root input law,
        # never an assertion that the physical body will do so.
        clock = t
        fade = 1.
        if capture_start_s is not None and t > capture_start_s:
            s = min(1., (t - capture_start_s) / .2)
            fade = 1. - (10. * s ** 3 - 15. * s ** 4 + 6. * s ** 5)
            clock = capture_start_s + (t - capture_start_s) * fade
        root = root_at(min(clock, end))
        if profile != "recorded" and clock > end:
            u = clock - end
            omega = 2. * np.pi / amplitude["period_s"]
            ramp = min(1., u / .5)
            ramp = 10. * ramp ** 3 - 15. * ramp ** 4 + 6. * ramp ** 5
            signal = ramp * np.array((np.sin(omega * u), .7 * np.sin(1.3 * omega * u), .4 * np.sin(.8 * omega * u)))
            root[:3] += amplitude["translation_m"] * signal
            mujoco.mju_quatIntegrate(root[3:], amplitude["rotation_rad"] * signal[::-1], 1.)
        if profile == "incompatible" and t > 1.5:
            root[0] += .021
        return root

    return boundary, motion, dict(profile=profile, native_trace_span_s=end, native_trace_rows=len(times),
        root_prefix=value(roots), relative_times_s=value(times), counterfactual_amplitudes=amplitude,
        interpolation="linear translation and shortest-quaternion interpolation of SPARSE saved roots; not literal 1 ms history",
        stop_assumption="during capture/LOAD, input root returns to capture-entry root after a declared .2 s C2 time warp; then constant",
        physical_contact_or_readiness_verified=False)


def assess_hand_protocol(job, moving, *, boundary, root_motion, budget, fixture=None, reference_state=None, handoffs=None):
    """All hand phases on production reference kernels; lifecycle events are declared."""
    from dataclasses import replace
    import mujoco
    import numpy as np
    from boulder_v1.contact_geometry import Frame, canonical_geometry
    from boulder_v1.contact import CAPTURE_DISTANCE, CAPTURE_ORIENTATION, CAPTURE_SPEED
    from boulder_v1.contact_ik import solve_hand_reference
    from boulder_v1.contact_motion import (RootReferenceGuide, initialize_contact_reference,
        sample_contact_reference, finish_contact_move, assess_reference_interval)
    from boulder_v1.contact_reference import ContactContinuationSpec
    from boulder_v1.foot_planning import FootPathSpec
    from boulder_v1.geometry_preflight import contact_pairs
    from boulder_v1.reference_control import ProjectionWorkspace
    from boulder_v1.schema import Limb
    from boulder_v1.single_hand import _plan_contact_hand, reach_frame, minimum_jerk
    from boulder_v1.static_state import initialize_static_reference
    from boulder_v1.support_allocation import support_allocation_scope
    from scripts.functional_climbing_support import build_exact_fixture, value
    from scripts.preflight_contact_pipeline import _check_reference_support

    bundle = build_exact_fixture(job) if fixture is None else fixture
    model, _, scene, profile, _, _ = bundle
    if reference_state is not None:
        scene = replace(scene, start_configuration=dict(reference_state.contact_ids))
        bundle = replace(bundle, scene=scene)
    dt, path = job["timestep"], FootPathSpec(**job["foot_path"])
    spec = ContactContinuationSpec(**job["reference_continuation"])
    contacts = dict(scene.start_configuration)
    support = {l: h for l, h in contacts.items() if l != moving}
    target_id = "reach_target" if moving == Limb.RIGHT_HAND else "left_reach_target"
    target = canonical_geometry(scene.region(target_id)).hand_frame
    final_contacts = {**contacts, moving: target_id}
    state = (initialize_contact_reference(model, boundary["qpos"], boundary["q_ref"], boundary["qd_ref"], contacts, time_s=0.)
             if reference_state is None else reference_state)
    workspace = ProjectionWorkspace(model)
    qi = model.jnt_qposadr[model.actuator_trnid[:, 0]]
    vi = model.jnt_dofadr[model.actuator_trnid[:, 0]]
    joints = [model.joint(f"{moving.value.lower().split('_')[0]}_{name}").id
              for name in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist")]
    arm = model.jnt_qposadr[joints]
    result = dict(complete=False, reference_pipeline_feasible=False, native_dispatch_ready=False,
        native_steps=0, native_episodes=0, physical_success=False, native_capture_verified=False,
        phases={}, events=[], failure=None, moving=moving.value, goal=target_id,
        scope="Full hand reference protocol with declared changing roots and hypothetical allocations; NOT physical lifecycle/readiness")
    phase, capture_start, desired = "INPUT", None, state.anchors[moving]
    phase_root_guide = None

    def measured():
        pose = np.asarray(boundary["qpos"] if state.accepted_index == 0 else state.q_ref).copy()
        pose[:7] = root_motion(state.time_s, phase=phase, capture_start_s=capture_start)
        return pose

    def enter(name):
        nonlocal phase, phase_root_guide
        phase = name
        phase_root_guide = RootReferenceGuide((tuple(measured()[:7]),), dt, state.time_s)
        result["phases"][name] = dict(commands=0, pair_checks=0, support_allocations=0,
            max_speed_rad_s=0., max_acceleration_rad_s2=0., begin_time_s=state.time_s)

    def advance(nominal, *, plan=None, index=None, locked=False):
        nonlocal state
        budget.stage = f"HAND/{phase}[{result['phases'][phase]['commands'] + 1}]"
        budget.check()
        active = contacts if phase in ("SOURCE_ALIGNMENT", "SOURCE_STABILIZE", "LOAD_TRANSFER", "RELEASE_CLEARANCE") else final_contacts if phase in ("REACH", "CAPTURE", "SETTLE") else support
        proposal = sample_contact_reference(model, measured(), state, moving, desired, nominal,
            dt=dt, spec=path, phase=phase, time_s=state.time_s, allowed_pairs=contact_pairs(model, active),
            plan=plan, index=index, locked=locked, landing=phase in ("CAPTURE", "SETTLE"), workspace=workspace,
            root_guide=phase_root_guide)
        if not proposal.feasible:
            result["rejected"] = value(dict(failure=proposal.failure, metadata=proposal.metadata))
            raise ValueError(proposal.reason)
        rate = np.asarray(proposal.qd_ref)
        speed = float(np.max(np.abs(rate[vi])))
        acceleration = float(np.max(np.abs(rate[vi] - np.asarray(state.qd_ref)[vi]))) / dt
        if speed > .5 + 1e-10 or acceleration > 2. + 1e-7 or proposal.governor_state.anchors != state.anchors:
            raise ValueError("Hand protocol changed motor limits or persistent anchors")
        row = result["phases"][phase]
        row["commands"] += 1
        row["pair_checks"] += proposal.metadata["geometry"]["checked_pairs"]
        row["max_speed_rad_s"] = max(row["max_speed_rad_s"], speed)
        row["max_acceleration_rad_s2"] = max(row["max_acceleration_rad_s2"], acceleration)
        state = proposal.governor_state
        if state.accepted_index % 20 == 0 or row["commands"] == 1:
            intents = (contacts, support) if phase == "LOAD_TRANSFER" else (support,) if phase in ("RELEASE_CLEARANCE", "THREE_POINT", "REACH") else (final_contacts,) if phase in ("CAPTURE", "SETTLE") else (contacts,)
            for intent in intents:
                _check_reference_support(bundle, measured(), intent, budget=budget)
                row["support_allocations"] += 1

    try:
        enter("SOURCE_ALIGNMENT")
        alignment = _plan_contact_hand(model, measured(), state, moving, desired, contacts, dt=dt, path=path, spec=spec)
        if not alignment.feasible:
            raise ValueError(alignment.reason)
        for index, pose in enumerate(alignment.qpos[1:], 1):
            advance(pose, plan=alignment, index=index)
        for name, duration in (("SOURCE_STABILIZE", 2.), ("LOAD_TRANSFER", 2.)):
            enter(name)
            for _ in range(round(duration / dt)):
                advance(state.q_ref)
        enter("RELEASE_CLEARANCE")
        source = state.anchors[moving]
        clear = Frame(tuple(np.asarray(source.position) + .01 * np.asarray(source.normal)), source.rotation)
        seed = np.asarray(state.q_ref).copy()
        seed[:7] = measured()[:7]
        guide = solve_hand_reference(model, seed, moving, clear)
        if not guide.converged:
            raise ValueError(guide.reason)
        incoming = np.asarray(state.q_ref).copy()
        for k in range(round(.5 / dt)):
            desired = reach_frame(source, clear, (k + 1) * dt, .5, 0.)
            b, _ = minimum_jerk((k + 1) * dt, .5)
            nominal = incoming.copy()
            nominal[arm] = (1. - b) * incoming[arm] + b * np.asarray(guide.qpos)[arm]
            advance(nominal)
        clearance = assess_reference_interval(model, measured(), state.q_ref, dt=dt,
            allowed_pairs=contact_pairs(model, support), clearance_m=path.clearance_margin_m)
        result["pre_detach_clearance"] = value(clearance)
        if not clearance["feasible"]:
            raise ValueError("Declared actual full-palm/source interval clearance is not admitted before detach")
        result["events"].append(dict(kind="SYNTHETIC_RELEASE", time_s=state.time_s, observed=False))
        enter("THREE_POINT")
        desired = clear
        for _ in range(round(.5 / dt)):
            advance(state.q_ref)
        enter("REACH")
        seed = np.asarray(state.q_ref).copy()
        seed[:7] = measured()[:7]
        endpoint = solve_hand_reference(model, seed, moving, target)
        if not endpoint.converged:
            raise ValueError(endpoint.reason)
        incoming = np.asarray(state.q_ref).copy()
        previous_point = np.asarray(clear.position)
        previous_speed, previous_gap = float("inf"), float("inf")
        for k in range(round(6. / dt)):
            desired = reach_frame(clear, target, (k + 1) * dt, 3., .02)
            b, _ = minimum_jerk((k + 1) * dt, 3.)
            nominal = incoming.copy()
            nominal[arm] = (1. - b) * incoming[arm] + b * np.asarray(endpoint.qpos)[arm]
            advance(nominal)
            scratch = mujoco.MjData(model)
            scratch.eq_active[:] = False
            scratch.qpos[:] = measured()
            mujoco.mj_kinematics(model, scratch)
            site = scratch.site(moving.value.lower() + "_site")
            point = site.xpos.copy()
            speed = float(np.linalg.norm(point - previous_point)) / dt
            gap = float(np.linalg.norm(point - target.position))
            eligible = (gap <= CAPTURE_DISTANCE
                and site.xmat.reshape(3, 3)[:, 2] @ target.normal >= CAPTURE_ORIENTATION
                and speed <= CAPTURE_SPEED and (k + 1) * dt >= 3.1 - 1e-12
                and speed <= previous_speed and gap <= previous_gap)
            previous_point = point
            previous_speed, previous_gap = speed, gap
            if eligible:
                break
        else:
            raise ValueError("Declared kinematic hand entry never reaches the unchanged capture geometry/speed gates")
        capture_start = state.time_s
        result["events"].append(dict(kind="SYNTHETIC_CAPTURE", time_s=capture_start, observed=False))
        result["capture_policy"] = "endpoint_settle; unchanged geometry/speed and nonincreasing gap/speed after reach+0.1s"
        enter("CAPTURE")
        desired = target
        capture = _plan_contact_hand(model, measured(), state, moving, target, final_contacts,
                                    dt=dt, path=path, spec=spec, capture=True)
        if not capture.feasible:
            raise ValueError(capture.reason)
        for index, pose in enumerate(capture.qpos[1:], 1):
            advance(pose, plan=capture, index=index)
        if any(state.qd_ref):
            raise ValueError("Online hand capture did not stop exactly")
        state = replace(state, locked=True)
        enter("SETTLE")
        for _ in range(round(.5 / dt) + 1):
            advance(state.q_ref, locked=True)
        produced = np.asarray(state.q_ref).copy()
        produced[:7] = measured()[:7]
        with support_allocation_scope("constrained"):
            admitted, _ = initialize_static_reference(model, mujoco.MjData(model),
                replace(scene, start_configuration=final_contacts), profile, produced, final_contacts)
        state = finish_contact_move(model, state, admitted, moving, target, final_contacts)
        if handoffs is not None:
            handoffs.update(state=state, reference=admitted, measured=produced.copy())
        result.update(complete=True, reference_pipeline_feasible=True, final_reference=value(admitted),
            final_reference_state=value(state), total_commands=state.accepted_index,
            final_reference_rate_exact_zero=not any(state.qd_ref), produced_static_reference_admitted=True,
            native_readiness_verified=False, nominal_root_or_pelvis_rise_is_physical=False)
    except Exception as error:
        result["failure"] = dict(phase=phase, reason=str(error), error_type=type(error).__name__)
    return value(result)


def assess_connected_protocol(job, *, boundary, motion, declaration, budget, order, moving_hand):
    """Two complete reference transfers, one model/history; no physical acquisition."""
    import copy
    import mujoco
    import numpy as np
    from boulder_v1.contact_motion import begin_contact_move
    from boulder_v1.schema import Limb
    from scripts.functional_climbing_support import build_exact_fixture, value
    from scripts.preflight_contact_pipeline import assess_contact_pipeline

    fixture = build_exact_fixture(job)
    foot_move = next(move for move in job["moves"] if move[0].endswith("FOOT"))
    baseline = np.asarray(declaration["root_prefix"][0])
    old_rotation = np.empty(9)
    mujoco.mju_quat2Mat(old_rotation, baseline[3:])
    state, reference, measured = None, None, np.asarray(boundary["qpos"])
    results, proof = [], []
    for role in order.split("-"):
        budget.check()
        collector = {}
        current_job = copy.deepcopy(job)
        current_job["moves"] = [foot_move]
        current_boundary = copy.deepcopy(boundary)
        current_motion = motion
        if state is not None:
            incoming = state
            state = begin_contact_move(fixture.model, state, measured, reference,
                                       state.contact_ids, time_s=state.time_s)
            origin, epoch = measured[:7].copy(), state.time_s
            new_rotation = np.empty(9)
            mujoco.mju_quat2Mat(new_rotation, origin[3:])
            transform = new_rotation.reshape(3, 3) @ old_rotation.reshape(3, 3).T

            def current_motion(t, *, phase, capture_start_s=None, origin=origin, epoch=epoch, transform=transform):
                q = motion(t - epoch, phase=phase,
                    capture_start_s=None if capture_start_s is None else capture_start_s - epoch)
                mapped = origin.copy()
                mapped[:3] += transform @ (q[:3] - baseline[:3])
                rotation = np.empty(9)
                mujoco.mju_quat2Mat(rotation, q[3:])
                mujoco.mju_mat2Quat(mapped[3:], (transform @ rotation.reshape(3, 3)).ravel())
                return mapped

            current_boundary = dict(qpos=value(measured), q_ref=value(state.q_ref), qd_ref=value(state.qd_ref),
                qdd_ref=value(state.qdd_ref), provenance=dict(interpretation="EXACT generated reference handoff, NOT native state or contact evidence"))
            moving = moving_hand if role == "hand" else Limb(foot_move[0])
            proof.append(dict(motors_exact=state.q_ref == incoming.q_ref, rates_exact=state.qd_ref == incoming.qd_ref,
                derivatives_exact=state.qdd_ref == incoming.qdd_ref, anchors_exact=state.anchors == incoming.anchors,
                clock_exact=state.time_s == incoming.time_s, accepted_cursor_exact=state.accepted_index == incoming.accepted_index,
                lifecycle="SYNTHETIC contact intent only; native acquisition remains unverified"))
            current_job["goal_contacts"] = value({**state.contact_ids,
                moving: "reach_target" if moving == Limb.RIGHT_HAND else "left_reach_target" if moving.is_hand else foot_move[1]})
        else:
            current_job["goal_contacts"] = value({**fixture.scene.start_configuration, Limb(foot_move[0]): foot_move[1]})
        if role == "foot":
            assessed = assess_contact_pipeline(current_job, budget=budget, source_boundary=current_boundary,
                root_motion=current_motion, fixture=fixture, reference_state=state, handoffs=collector)
            if assessed["reference_pipeline_feasible"]:
                state, reference, measured = collector[.5]
        else:
            assessed = assess_hand_protocol(current_job, moving_hand, boundary=current_boundary,
                root_motion=current_motion, budget=budget, fixture=fixture, reference_state=state, handoffs=collector)
            if assessed["reference_pipeline_feasible"]:
                state, reference, measured = collector["state"], collector["reference"], collector["measured"]
        results.append(assessed)
        if not assessed["reference_pipeline_feasible"]:
            break
    feasible = (len(results) == 2 and all(r["reference_pipeline_feasible"] for r in results)
                and all(all(v for k, v in row.items() if k != "lifecycle") for row in proof))
    return dict(complete=len(results) == 2, reference_pipeline_feasible=feasible, native_review_readiness=feasible,
        moves=results,
        handoff_proof=proof, failure=next((r.get("failure") for r in results if not r["reference_pipeline_feasible"]), None),
        native_steps=0, native_episodes=0, native_dispatch_ready=False, physical_success=False,
        scope="Connected hand/foot REFERENCE prerequisites only; no native contact/readiness, actual pelvis rise or climbing demonstration")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--plan", action="store_true")
    modes.add_argument("--run", action="store_true")
    parser.add_argument("--side", choices=("LF", "RF"), required=True)
    parser.add_argument("--profile", choices=("recorded", "coupled", "incompatible"), default="coupled")
    parser.add_argument("--protocol", choices=("foot", "hand", "hand-foot", "foot-hand"), default="foot")
    parser.add_argument("--hand", choices=("LEFT_HAND", "RIGHT_HAND"), default="RIGHT_HAND")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    request = dict(side=args.side, profile=args.profile, protocol=args.protocol, hand=args.hand, native_steps=0, native_episodes=0,
        training=False, approval_created=False, max_wall_s=3600., max_rss_gib=2., workers=1,
        scope="Full production reference phases with declared changing-root inputs; NOT physical contact, success or native authorization")
    if args.plan:
        print(json.dumps(request, indent=2))
        return 0
    if args.output is None:
        parser.error("--run requires a new --output")
    from scripts.run_reliability_tests import (guard_child_processes, install_guards,
        install_io_fence, runtime_identity, source_hashes)
    runtime = runtime_identity()
    sys.dont_write_bytecode = True
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    guards = install_guards()
    for directory in CLOSED:
        install_io_fence(guards, directory)
    guard_child_processes(guards)
    from scripts.preflight_functional_architecture import checked_output, inventory
    from scripts.functional_climbing_support import ResourceBudget, read_json, write_json
    from scripts.preflight_contact_pipeline import assess_contact_pipeline

    output = checked_output(args.output)
    if any(output.is_relative_to(p) for p in CLOSED):
        raise ValueError("Closed native trees cannot contain new diagnostics")
    output.mkdir(exist_ok=False)
    started = time.monotonic()
    sources = source_hashes()
    preserved = {str(p.relative_to(ROOT)): inventory(p) for p in CLOSED}
    write_json(output / "inputs.json", dict(request=request, runtime=runtime, sources=sources, preserved=preserved))
    result, errors = None, []
    with ResourceBudget(wall_s=request["max_wall_s"], rss_gib=request["max_rss_gib"]) as budget:
        try:
            config = json.loads((ROOT / "configs/functional_climbing_native_continuation_v3.json").read_text())
            job = next(j for j in config["jobs"] if j["id"] == args.side + "-bench-1ms")
            job["foot_path"]["tracking_mode"] = "contact"
            boundary, motion, declaration = changing_root(args.side, args.profile)
            write_json(output / "root-inputs.json", dict(job=job, declaration=declaration, boundary=boundary))
            if args.protocol == "hand":
                from boulder_v1.schema import Limb
                result = assess_hand_protocol(job, Limb(args.hand), boundary=boundary, root_motion=motion, budget=budget)
            elif args.protocol in ("hand-foot", "foot-hand"):
                from boulder_v1.schema import Limb
                result = assess_connected_protocol(job, boundary=boundary, motion=motion, declaration=declaration,
                    budget=budget, order=args.protocol, moving_hand=Limb(args.hand))
            else:
                result = assess_contact_pipeline(job, budget=budget, source_boundary=boundary, root_motion=motion)
            write_json(output / "pipeline.json", result)
            budget.check()
        except BaseException as error:
            errors.append(f"{type(error).__name__}: {error}")
    after = source_hashes()
    unchanged = all(inventory(p) == preserved[str(p.relative_to(ROOT))] for p in CLOSED)
    if after != sources or not unchanged or guards.violations or budget.exceeded:
        errors.append("Source, evidence preservation, guard or resource check failed")
    diagnostic_complete = not errors and result is not None
    negative_expected = (args.profile == "incompatible" and diagnostic_complete
        and not result["reference_pipeline_feasible"] and result.get("failure") is not None
        and "correction limits" in result["failure"].get("reason", ""))
    report = dict(request=request, result=result, errors=errors, wall_s=time.monotonic() - started,
        finished_utc=datetime.now(timezone.utc).isoformat(), sources_unchanged=after == sources,
        sealed_evidence_unchanged=unchanged, guard_violations=guards.violations, guard_coverage=guards.coverage,
        resources=budget.metrics(), diagnostic_complete=diagnostic_complete,
        complete=bool(diagnostic_complete and result.get("complete")), negative_expectation_met=negative_expected,
        reference_pipeline_feasible=bool(not errors and result and result["reference_pipeline_feasible"]),
        native_dispatch_ready=False, native_steps=0, native_episodes=0, physical_success=False)
    write_json(output / "report.json", report)
    print(json.dumps({**{k: report[k] for k in ("complete", "reference_pipeline_feasible", "errors", "wall_s")},
        "failure": result.get("failure") if result else None}))
    return 0 if (report["reference_pipeline_feasible"] and args.profile != "incompatible") or negative_expected else 1


if __name__ == "__main__":
    raise SystemExit(main())
