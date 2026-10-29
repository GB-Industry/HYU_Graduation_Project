#!/usr/bin/env python3
"""Bounded non-stepping controller verification on existing native observations."""
from pathlib import Path
import argparse
import json
import time

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "outputs/macro1-contact-control-qualification-plan-v1"


def recorded_case(name="LF-contact-1ms"):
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

    record = read_json(NATIVE / "jobs" / name / "functional-evidence.json")
    bundle = build_exact_fixture(record["job"])
    if bundle.inputs["model_xml_sha256"] != record["fixture_inputs"]["model_xml_sha256"]:
        raise ValueError("Historical physical model changed")
    raw = record["moves"][0]["underlying_result"]
    terminal, state = raw["terminal_observation"], raw["final_reference_state"]
    data = mujoco.MjData(bundle.model)
    for key in ("qpos", "qvel", "ctrl", "eq_active"):
        getattr(data, key)[:] = terminal[key]
    data.time = terminal["time_s"]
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
    manager.contact_snapshot = lambda: SimpleNamespace(
        configuration={Limb(l): h for l, h in terminal["declared_support_contacts"].items()},
        feet=FootSupportSensor().measure(bundle.model, data, bundle.scene))
    return bundle, data, manager, record, state


def verify(name, budget):
    import numpy as np
    from boulder_v1.contact_geometry import Frame
    from boulder_v1.schema import Limb
    from boulder_v1.static_state import _integration_state
    from boulder_v1.whole_body_control import solve_whole_body

    bundle, data, manager, record, state = recorded_case(name)
    terminal = record["moves"][0]["underlying_result"]["terminal_observation"]
    frames = {Limb(l): Frame(tuple(v["position"]), tuple(map(tuple, v["rotation"]))) for l, v in state["anchors"].items()}
    results = []
    # Independent saved observations, not a rollout or adoption of QP predictions.
    with np.load(NATIVE / "jobs" / name / "trajectory.npz", allow_pickle=False) as archive:
        selected = np.flatnonzero(archive["time_s"] >= 2. - 1e-10)[::5].tolist()
        if len(archive["time_s"]) - 1 not in selected:
            selected.append(len(archive["time_s"]) - 1)
        for i in selected:
            budget.check()
            for key in ("qpos", "qvel", "ctrl", "eq_active"):
                getattr(data, key)[:] = archive[key][i]
            data.time = float(archive["time_s"][i])
            before = _integration_state(bundle.model, data).tobytes()
            remaining = max(bundle.model.opt.timestep, 3. - data.time)
            proposal = solve_whole_body(bundle.model, data, manager, frames, state["anchor_root_qpos"],
                terminal["q_ref"], np.zeros(bundle.model.nv), remaining_s=remaining)
            if _integration_state(bundle.model, data).tobytes() != before:
                raise ValueError("Controller query modified a recorded observation")
            results.append(dict(row=i, time_s=data.time, feasible=proposal.feasible, reason=proposal.reason,
                metadata=dict(proposal.metadata)))
    return dict(case=name, independent_observations=results, all_admitted=all(r["feasible"] for r in results),
        scope="Saved qpos/qvel/ctrl/equalities; terminal posture guide and capacities held for ablation; zero warmstart, not literal native-force replay or accepted reference stream",
        native_steps=0, native_episodes=0, physical_success=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from scripts.run_reliability_tests import runtime_identity, install_guards, install_io_fence, guard_child_processes, source_hashes
    runtime = runtime_identity()
    guards = install_guards()
    install_io_fence(guards)
    guard_child_processes(guards)
    from scripts.assess_contact_formulation import PROTECTED
    from scripts.preflight_functional_architecture import checked_output, inventory
    from scripts.functional_climbing_support import ResourceBudget, write_json
    output = checked_output(args.output)
    output.mkdir(exist_ok=False)
    sources = source_hashes()
    preserved = {str(p): inventory(p) for p in PROTECTED}
    write_json(output / "inputs.json", dict(runtime=runtime, sources=sources, protected=preserved))
    errors, results = [], []
    started = time.monotonic()
    with ResourceBudget(wall_s=600., rss_gib=2.) as budget:
        try:
            for name in ("LF-contact-1ms", "RF-contact-1ms"):
                results.append(verify(name, budget))
        except BaseException as error:
            errors.append(f"{type(error).__name__}: {error}")
    if sources != source_hashes() or any(inventory(p) != preserved[str(p)] for p in PROTECTED) or guards.violations or budget.exceeded:
        errors.append("Source/preservation/guard/resource failure")
    complete = not errors and len(results) == 2
    write_json(output / "report.json", dict(complete=complete, results=results, errors=errors,
        all_instantaneous_commands_admitted=complete and all(r["all_admitted"] for r in results),
        wall_s=time.monotonic() - started, resources=budget.metrics(), guard_violations=guards.violations,
        native_steps=0, native_episodes=0, physical_success=False, future_contact_or_stability_certified=False))
    print(json.dumps(dict(complete=complete, errors=errors, cases=[dict(case=r["case"], admitted=r["all_admitted"],
        observations=len(r["independent_observations"])) for r in results])))
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
