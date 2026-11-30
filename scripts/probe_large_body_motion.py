#!/usr/bin/env python3
"""Bounded Native CPU motion probes; geometry, guarded motion and transfer entry are separate."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from time import monotonic

import mujoco
import numpy as np

if __package__:
    from .probe_stance_authority import CALM, ROM_TOL, SETTLE, SPANS, WINDOW, reference_tick
    from .qualify_unified_contact import MotorMap
else:
    from probe_stance_authority import CALM, ROM_TOL, SETTLE, SPANS, WINDOW, reference_tick
    from qualify_unified_contact import MotorMap
from boulder_v1.contact_geometry import Frame, canonical_geometry
from boulder_v1.motion_support import estimate_support_torques
from boulder_v1.schema import ClimberProfile, Limb
from boulder_v1.support import FORCE_TOLERANCE, MAX_SLIP_SPEED, MIN_FOOT_LOAD, MIN_NORMAL_ALIGNMENT
from boulder_v1.unified_body import Variant
from boulder_v1.unified_contact import build_contact_model
from boulder_v1.unified_layouts import UNIFIED_LAYOUT_NAMES, make_unified_layout
from boulder_v1.unified_native import NativeContactEnv, ReleaseReason
from boulder_v1.unified_preparation import prepare_unified_source
from boulder_v1.whole_body_reference import solve_whole_body_reference


MOTION_TARGETS_M = {"medium": .060, "large": .100}
LIMBS = tuple(Limb)
LABELS = ("LH", "RH", "LF", "RF")
FEET = np.arange(2, 4)
EPOCHS = ("applied", "endpoint", "current")
ENTRY_S, UNLOAD_S, CLEAR_M = .20, .10, .0002


@dataclass(frozen=True)
class Command:
    offsets: dict = field(default_factory=dict)  # multiples of the historical per-family span
    ramp_s: float = 0.
    duration_s: float = 3.


CASES = {
    "neutral": Command(),
    "roll": Command({"waist_roll": -1.}),
    # Extend the historical span, not the compiled ROM or reference rate limits.
    "roll-rom": Command({"waist_roll": -1.55}, 1.25, 4.),
    "roll-ankle": Command({"waist_roll": -1., "right_ankle_roll": .65}),
    "roll-arm": Command({"waist_roll": -1., "right_elbow": .75}),
    "roll-knee": Command({"waist_roll": -1., "right_knee": .60, "right_hip_pitch": .40}, 1., 4.),
    "roll-combined": Command({"waist_roll": -1.55, "right_ankle_roll": .65, "right_elbow": .75,
                              "right_knee": .60, "right_hip_pitch": .40}, 1.50, 4.5),
    "roll-coordinated": Command({"waist_roll": -1.10, "right_elbow": .85,
                                 "right_knee": .60, "right_hip_pitch": .40}, 1.75, 4.5),
    "roll-large": Command({"waist_roll": -1.10, "right_elbow": 1.45,
                           "right_knee": .82, "right_hip_pitch": .50}, 2.1, 5.),
    "rise": Command({"left_knee": -.65, "right_knee": -.65,
                     "left_hip_pitch": -.40, "right_hip_pitch": -.40}, 1., 4.),
}


def smooth(x):
    x = np.clip(x, 0., 1.)
    return x * x * (3. - 2. * x)


def speed(d, motors):
    return np.array([np.linalg.norm(d.qvel[:3]), np.linalg.norm(d.qvel[3:6]),
                     np.abs(d.qvel[motors.vadr]).max()])


def span(name):
    return SPANS[name.removeprefix("left_").removeprefix("right_").split("_")[0]]


def pair(cm, i, h):
    return frozenset((int(cm.limb_geoms[i]), int(cm.hold_geoms[h])))


def guard(env, step, motors, required, allowed):
    """The earlier stance probe's guards, with pair and epoch attribution."""
    d, m = env.data, env.model
    failures = {}
    q = d.qpos[motors.qadr]
    if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()):
        failures["state"] = ["nonfinite"]
    outside = (q < motors.limits[:, 0] - ROM_TOL) | (q > motors.limits[:, 1] + ROM_TOL)
    if outside.any():
        failures["ROM"] = [n for n, bad in zip(motors.names, outside) if bad]
    if d.qfrc_applied.any() or d.xfrc_applied.any() or d.qfrc_actuator[:6].any():
        failures["actuation"] = ["nonmotor"]
    if step.release_reason.any():
        failures["release"] = [f"{LABELS[i]}:{ReleaseReason(int(r)).name}"
                               for i, r in enumerate(step.release_reason) if r]
    for name, e in zip(EPOCHS, (step.applied, step.endpoint, step.current)):
        issues = []
        for i, h in required.items():
            if i < 2:
                if e.hand_hold[i] != h or not e.grip_valid[i]:
                    issues.append(f"{LABELS[i]}:grip")
            else:
                if not e.foot_support[i-2, h]:
                    issues.append(f"{LABELS[i]}:support")
                if e.contacts.slip_mps[i, h] > MAX_SLIP_SPEED:
                    issues.append(f"{LABELS[i]}:slip")
        for loaded in sorted(map(sorted, e.loaded_pairs - allowed)):
            issues.append("unexpected_load:" + "/".join(m.geom(int(g)).name for g in loaded))
        if issues:
            failures[name] = issues
    return failures


class EntryAuditEnv(NativeContactEnv):
    """Measure raw moving-pair loads and gaps at the owner's three solve epochs."""

    def __init__(self, cm, pose, moving):
        self.moving = moving
        self.audit = {}
        super().__init__(cm, pose)

    def _measure(self, d, time_s, active_eq, qvel):
        e = super()._measure(d, time_s, active_eq, qvel)
        cm, i = self.contact_model, self.moving
        src, dst = int(cm.source[i]), int(cm.destinations[i])
        m = self.model
        gap = [mujoco.mj_geomDistance(m, d, int(cm.limb_geoms[i]), int(cm.hold_geoms[h]), 1., None)
               for h in (src, dst)]
        raw_collision, raw_normal, raw_slip = 0., 0., 0.
        tread_valid, dest_tread_valid, touch = True, True, False
        source, destination = pair(cm, i, src), pair(cm, i, dst)
        wrench = np.empty(6)
        for j, c in enumerate(d.contact):
            geoms = frozenset((c.geom1, c.geom2))
            if geoms not in (source, destination) or not self._assembled(d, j, c):
                continue
            old = geoms == source
            if not old:
                touch |= c.dist <= 0.
            mujoco.mj_contactForce(m, d, j, wrench)
            if old:
                raw_collision += np.linalg.norm(wrench[:3])
                raw_normal += max(0., wrench[0])
            if i >= 2 and np.linalg.norm(wrench[:3]) > FORCE_TOLERANCE:
                h = src if old else dst
                fn, f = wrench[0], wrench[1:3]
                n = c.frame[:3] * (1. if c.geom2 == cm.limb_geoms[i] else -1.)
                v = self._pair_velocity(d, i, h, c.pos, qvel)
                slip = np.linalg.norm(v - n * (v @ n))
                friction_ok = (np.linalg.norm(f) <= min(c.friction[:2]) * fn + FORCE_TOLERANCE
                               if cm.variant is Variant.BODY else
                               np.sum(np.abs(f) / np.maximum(c.friction[:2], 1e-12)) <= fn + FORCE_TOLERANCE)
                sole_n = d.geom_xmat[cm.limb_geoms[i]].reshape(3, 3)[:, 2]
                valid = bool(-self.rules.max_penetration_m < c.dist <= 0. and friction_ok and
                             min(sole_n @ n, cm.foot_normals[h] @ n) >= MIN_NORMAL_ALIGNMENT and slip <= MAX_SLIP_SPEED)
                if old:
                    raw_slip = max(raw_slip, slip)
                    tread_valid &= valid
                else:
                    dest_tread_valid &= valid
        actual = max(e.equality_N[i], np.linalg.norm(e.load_world[i])) if i < 2 else raw_normal
        self.audit[id(e)] = (actual, raw_collision, *gap, *e.manifold_count[i, [src, dst]], raw_slip,
                             tread_valid, touch, dest_tread_valid)
        return e


def foot_reference(env, motors, moving, *, landing, lift_m=.032):
    """One scratch IK goal from the measured state; return only selected hinge angles."""
    cm, m, d = env.contact_model, env.model, env.data
    limb = LIMBS[moving]
    q = d.qpos.copy()
    side = "left_" if moving == 2 else "right_"
    selected = np.array([motors.legs[i] and n.startswith(side) for i, n in enumerate(motors.names)])

    def frame(pos, rot):
        return Frame(tuple(pos), tuple(map(tuple, rot.reshape(3, 3))))

    frames = {l: frame(d.site_xpos[cm.limb_sites[i]], d.geom_xmat[cm.limb_geoms[i]] if l.is_foot
                       else d.site_xmat[cm.limb_sites[i]]) for i, l in enumerate(LIMBS)}
    holds = dict(cm.layout.scene.start_configuration)
    h = cm.destinations[moving] if landing else cm.source[moving]
    geometry = canonical_geometry(cm.layout.scene.region(cm.hold_ids[h]))
    rot = np.asarray(geometry.foot_frame.rotation)
    holds[limb] = cm.hold_ids[h]
    if landing:
        # Move across above the target, then lower onto its real tread.
        end = np.asarray(geometry.foot_frame.position) + rot @ (0., .01, -.0001)
        waypoints = (frame(end + rot @ (0., 0., .025), rot), frame(end, rot))
    else:
        old = frames[limb]
        waypoints = (frame(np.asarray(old.position) + rot @ (0., -.010, lift_m), np.asarray(old.rotation)),)
    root = frame(q[:3], d.xmat[m.body("climber_root").id])
    waist = {n: float(q[m.joint(n).qposadr[0]]) for n in ("waist_yaw", "waist_pitch", "waist_roll")}
    references = []
    for target in waypoints:
        solution = solve_whole_body_reference(m, cm.layout.scene, ClimberProfile("motion-probe"), q, holds,
                     root_target=root, waist_target=waist, support_frames={**frames, limb: target},
                     max_iterations=55, tolerance=2e-6)
        if not solution.converged:
            raise ValueError(f"foot reference unresolved: {solution.reason}")
        q = np.asarray(solution.qpos)
        references.append(q[motors.qadr[selected]])
    return selected, references


class Probe:
    def __init__(self, variant, layout):
        self.cm = cm = build_contact_model(make_unified_layout(layout), variant)
        self.prep = prepare_unified_source(cm)
        self.motors = MotorMap.from_model(cm.native)
        self.root = cm.native.body("climber_root").id
        self.dt = float(cm.native.opt.timestep)
        self.src = cm.source
        self.required = dict(enumerate(map(int, self.src))) if (self.src >= 0).all() else {}
        self.allowed = {pair(cm, i, h) for i, h in self.required.items()}

    def geometry(self):
        """An optimistic segment-length filter, not IK, support or ROM qualification."""
        cm, m = self.cm, self.cm.native
        data = mujoco.MjData(m)
        pose_available = self.prep.qpos is not None and self.prep.failure_reason is None
        if pose_available:
            data.qpos[:] = self.prep.qpos
        mujoco.mj_kinematics(m, data)
        rows = {}
        for i, limb in enumerate(LIMBS):
            side = "left" if i % 2 == 0 else "right"
            names = ("upper_arm", "forearm", "hand") if limb.is_hand else ("thigh", "shin", "foot")
            a, b, c = (m.body(f"{side}_{n}") for n in names)
            links = [float(np.linalg.norm(p)) for p in (b.pos, c.pos, m.site(cm.limb_sites[i]).pos)]
            outer = sum(links)
            inner = max(0., 2. * max(links) - outer)
            h0, h1 = self.src[i], cm.destinations[i]
            target = data.site_xpos[cm.hold_sites[i, h1]]
            origin = data.xpos[a.id]
            radius = float(np.linalg.norm(target - origin)) if pose_available else None
            row = dict(source=cm.hold_ids[h0] if h0 >= 0 else None, target=cm.hold_ids[h1],
                       target_site_xyz_m=target.tolist(), segment_lengths_m=links,
                       proximal_radius_bounds_m=[inner, outer], radius_from_prepared_proximal_m=radius,
                       fraction_of_extension=radius / outer if radius is not None else None,
                       minimum_proximal_relocation_m=max(0., radius - outer, inner - radius) if radius is not None else None,
                       passes_coarse_length_screen=inner <= radius <= outer if radius is not None else None)
            if h0 >= 0:
                delta = target - data.site_xpos[cm.hold_sites[i, h0]]
                row.update(delta_xyz_m=delta.tolist(), source_to_target_m=float(np.linalg.norm(delta)))
            rows[LABELS[i]] = row
        return rows

    def trial(self, command, budget_s, *, moving=None, feet_fraction=None, unload_ramp_s=1., attempt_step=False,
              high_clearance=False):
        begin = monotonic()
        deadline = begin + budget_s
        cm, motors, dt = self.cm, self.motors, self.dt
        prep = self.prep
        if prep.failure_reason or prep.qpos is None or prep.torque_ff is None or not self.required:
            return dict(status="source_preparation_blocked", reason=prep.failure_reason), {}
        env = NativeContactEnv(cm, prep.qpos) if moving is None else EntryAuditEnv(cm, prep.qpos, moving)
        m, d = env.model, env.data
        ff = np.asarray(prep.torque_ff)
        base = np.asarray(prep.qpos)[motors.qadr]
        wanted = np.clip(base + np.array([span(n) * command.offsets.get(n, 0.) for n in motors.names]),
                         *motors.limits.T)
        ref, rate = base.copy(), np.zeros(m.nu)
        n0, n = round(SETTLE / dt), round(command.duration_s / dt)
        frames, failure, baseline = [], None, None
        foot = (FEET, self.src[2:])
        zero, acquire = np.zeros(2, dtype=int), np.ones(2, dtype=int)
        targets = self.src[:2]
        work = np.zeros(m.nu)
        entry = []
        gate = None
        entry_report = None
        alternative_ff = ff
        depart_tick = approach_tick = None
        unload_ticks = clear_ticks = stable_ticks = 0
        lift_ref = approach_refs = leg = None
        lift_normal = lift_min = None
        min_clear_gap = np.inf
        transfer_passed = False
        phase_codes = {name: i for i, name in enumerate(("settle", "stance", "unload", "depart", "approach", "stabilize"))}

        for tick in range(n0 + n):
            phase = "settle" if tick < n0 else ("stance" if moving is None else "unload")
            if depart_tick is not None:
                phase = "depart" if approach_tick is None else (
                    "approach" if "admitted_s" not in entry_report else "stabilize")
            if monotonic() >= deadline:
                failure = dict(kind="wall_time_budget", next_tick=tick + 1, phase=phase)
                break
            vel_pre = d.qvel[motors.vadr].copy()
            s0 = speed(d, motors)
            if tick == n0:
                baseline = (d.qpos[:3].copy(), d.subtree_com[self.root].copy(), d.site_xpos[cm.limb_sites].copy())
                if moving is not None:
                    # Charge the allocation to this trial; it is a prior, never a measured reaction.
                    entry_report = dict(moving=LIMBS[moving].value, source=cm.hold_ids[self.src[moving]],
                                        destination=cm.hold_ids[cm.destinations[moving]],
                                        departure_commanded=False, departure_qualified=False, transfer_qualified=False)
                    blockers = sorted({issue for issues, _ in entry for issue in issues})
                    if len(entry) != round(ENTRY_S / dt) or blockers:
                        failure = dict(kind="entry_blocked", phase="entry", reasons=blockers or ["missing entry samples"])
                        break
                    load0 = float(np.mean([load for _, load in entry]))
                    if load0 <= MIN_FOOT_LOAD:
                        failure = dict(kind="entry_blocked", phase="entry", reasons=["source not loaded"])
                        break
                    entry_report.update(source_load_N=load0, unload_max_N=.20 * load0,
                                        gate_dwell_s=UNLOAD_S, destination_clearance_min_m=CLEAR_M,
                                        unload_ramp_s=unload_ramp_s)
                    contacts = dict(cm.layout.scene.start_configuration)
                    contacts.pop(LIMBS[moving])
                    try:
                        allocation = estimate_support_torques(m, cm.layout.scene, ClimberProfile("motion-probe"),
                                                              d.qpos.copy(), contacts, allocation_mode="constrained",
                                                              motor_reserve_fraction=.1,
                                                              nominal_feet_fraction=feet_fraction)
                    except ValueError as exc:
                        failure = dict(kind="allocation_blocked", phase=phase, reasons=[str(exc)])
                        break
                    alternative_ff = np.array([allocation["torques_Nm"][name] for name in motors.names])
                    entry_report.update(nominal_feet_fraction=feet_fraction, three_support_motor_ff_Nm=alternative_ff.tolist())
                    if monotonic() >= deadline:
                        failure = dict(kind="wall_time_budget", next_tick=tick + 1, phase=phase)
                        break
            ff_now = ff
            try:
                if tick >= n0:
                    a = smooth((tick - n0) * dt / command.ramp_s) if command.ramp_s else 1.
                    goal = base + a * (wanted - base)
                    if phase == "depart":
                        goal[leg] = lift_ref
                    elif phase in ("approach", "stabilize"):
                        elapsed = (tick - approach_tick) * dt
                        # Keep one airborne waypoint for the cross-step, then lower.
                        goal[leg] = approach_refs[0 if elapsed < 1.45 else 1]
                    ref, rate = reference_tick(ref, rate, goal, motors.limits, dt)
                    if moving is not None:
                        ff_now = ff + smooth((tick - n0) * dt / unload_ramp_s) * (alternative_ff - ff)
                raw = (ff_now + motors.kp * (ref - d.qpos[motors.qadr]) - motors.kd * vel_pre) / motors.gear
                ctrl = np.clip(raw, *m.actuator_ctrlrange.T)
                intent = zero if tick else acquire
                if moving is not None:
                    env.audit.clear()
                result = env.step(ctrl, intent, targets)
            except (ValueError, RuntimeError) as exc:
                failure = dict(kind="operational_abort", tick=tick + 1, phase=phase, reasons=[str(exc)])
                break
            if phase == "depart":
                entry_report["departure_commanded"] = True
            required, allowed = self.required, self.allowed
            if phase in ("unload", "depart", "approach", "stabilize") and moving >= 2:
                # The source foot may lose its support bit only while still near the ledge.
                required = {i: h for i, h in required.items() if i != moving}
                if phase in ("approach", "stabilize"):
                    dst = int(cm.destinations[moving])
                    allowed = (allowed - {pair(cm, moving, self.src[moving])}) | {pair(cm, moving, dst)}
                    if phase == "stabilize":
                        required[moving] = dst
                    display = self.src[2:].copy()
                    display[moving-2] = dst
                    foot = (FEET, display)
            issues = guard(env, result, motors, required, allowed)
            if tick == 0 and not result.acquired.all():
                issues["capture"] = [f"{LABELS[i]}:{ReleaseReason(int(r)).name}" for i, r in
                                     enumerate(result.trial_reason) if not result.acquired[i]]
            s1 = np.maximum(s0, speed(d, motors))
            epochs = (result.applied, result.endpoint, result.current)
            current = result.current
            loads = np.stack([e.contacts.normal_N[foot] for e in epochs])
            slip = np.stack([e.contacts.slip_mps[foot] for e in epochs])
            calm = bool(np.all(s1 <= CALM))
            audit = None
            good = False
            if moving is not None:
                audit = np.array([env.audit[id(e)] for e in epochs])
                dest_clear = bool(np.all(audit[:, 3] > CLEAR_M) and np.all(audit[:, 5] == 0))
                src_clear = bool(np.all(audit[:, 2] > CLEAR_M) and np.all(audit[:, 4] == 0))
                if n0 - round(ENTRY_S / dt) <= tick < n0:
                    blockers = ([] if calm else ["entry not calm"]) + ([] if dest_clear else ["destination not clear"])
                    entry.append((blockers, float(audit[:, 0].mean())))
                if phase in ("unload", "depart"):
                    if not dest_clear:
                        issues["unload_target"] = ["destination not clear"]
                    if phase == "unload" and moving >= 2 and np.any(audit[:, 2] > CLEAR_M):
                        issues["unload_source"] = ["premature separation"]
                    if moving >= 2 and not audit[:, 7].all():
                        issues["unload_source_tread"] = [name for name, ok in zip(EPOCHS, audit[:, 7]) if not ok]
                    gate = np.full(3, entry_report["unload_max_N"])
                    if moving < 2:
                        gate = np.minimum(gate, .10 * cm.capacity[self.src[moving]] * env.stamina[moving])
                    if phase == "unload":
                        good = bool(not issues and (audit[:, 0] <= gate).all()
                                    and (moving >= 2 or (audit[:, 1] <= MIN_FOOT_LOAD).all()))
                        unload_ticks = unload_ticks + 1 if good else 0
                    else:
                        if clear_ticks and not src_clear:
                            issues["depart_source"] = ["lost source clearance"]
                        if np.any((audit[:, 2] <= CLEAR_M) & (audit[:, 0] > gate)):
                            issues["depart_source"] = ["source reloaded before separation"]
                        if src_clear and not issues:
                            if not clear_ticks:
                                entry_report["first_separation_s"] = float(d.time)
                            clear_ticks += 1
                            min_clear_gap = min(min_clear_gap, float(audit[:, 2].min()))
                if phase in ("approach", "stabilize"):
                    if not src_clear:
                        issues["approach_source"] = ["lost source clearance"]
                    if not audit[:, 9].all():
                        issues["destination_tread"] = [name for name, ok in zip(EPOCHS, audit[:, 9]) if not ok]
                    if audit[:, 8].any():
                        entry_report.setdefault("first_destination_touch_s", float(d.time))
                    if all(e.foot_support[moving-2, dst] and e.contacts.slip_mps[moving, dst] <= MAX_SLIP_SPEED
                           for e in epochs) and not issues:
                        entry_report.setdefault("admitted_s", float(d.time))
                        stable_ticks = stable_ticks + 1 if calm else 0
                        transfer_passed = stable_ticks >= round(WINDOW / dt)
                    else:
                        stable_ticks = 0
            if issues:
                kind = "operational_abort" if "state" in issues else "guard_failure"
                failure = dict(kind=kind, tick=tick + 1, time_s=float(d.time), phase=phase, reasons=issues,
                               foot_N=loads.tolist(), foot_slip_mps=slip.tolist())
                if kind == "operational_abort":
                    break
            reactions = np.vstack((-current.load_world, current.collision_world[foot]))
            work += np.abs(ctrl * motors.gear * vel_pre) * dt
            row = dict(qpos=d.qpos.copy(), qvel=d.qvel.copy(), time=float(d.time), anchors=m.eq_data.copy(),
                       eq_active=d.eq_active.copy(), ctrl=ctrl.copy(), ref_rad=ref.copy(), rate_rad_s=rate.copy(),
                       intent=intent.copy(), grip_target=targets.copy(), stamina=env.stamina.copy(),
                       force_world_N=reactions, foot_bands_N=current.contacts.regions_N[foot], foot_N=loads,
                       foot_slip_mps=slip, speed=s1, clean=not issues, calm=calm, unload_gate=good,
                       com_xyz_m=d.subtree_com[self.root].copy(), limb_xyz_m=d.site_xpos[cm.limb_sites].copy())
            if audit is not None:
                row["moving_pair_audit"] = audit
                row["unload_limit_N"] = gate if gate is not None else np.zeros(3)
                row["phase"] = phase_codes[phase]
            frames.append(row)
            if failure or transfer_passed:
                break
            if attempt_step:
                try:
                    if phase == "unload" and unload_ticks >= round(UNLOAD_S / dt) and (tick + 1 - n0) * dt >= unload_ramp_s:
                        lift_m = .032
                        if high_clearance:
                            lift_normal = cm.foot_normals[cm.destinations[moving]]
                            lift_min = float(d.site_xpos[cm.hold_sites[moving, cm.destinations[moving]]] @ lift_normal + .020)
                            lift_m = max(lift_m, lift_min - d.site_xpos[cm.limb_sites[moving]] @ lift_normal + .025)
                            if lift_m > .225:
                                raise ValueError("high-clearance lift exceeds the bounded 225 mm proposal")
                        leg, (lift_ref,) = foot_reference(env, motors, moving, landing=False, lift_m=lift_m)
                        depart_tick = tick + 1
                        entry_report.update(lift_start_s=float(d.time),
                                            lift_target_height_delta_m=float(lift_m),
                                            minimum_site_projection_before_approach_m=lift_min,
                                            moving_leg_motor_names=np.array(motors.names)[leg].tolist(),
                                            lift_reference_rad=lift_ref.tolist())
                    if phase == "depart" and clear_ticks >= round(UNLOAD_S / dt):
                        entry_report.update(departure_qualified=True, clear_dwell_earned_s=clear_ticks * dt,
                                            minimum_source_gap_during_clear_dwell_m=min_clear_gap)
                        if lift_min is None or d.site_xpos[cm.limb_sites[moving]] @ lift_normal >= lift_min:
                            leg, approach_refs = foot_reference(env, motors, moving, landing=True)
                            approach_tick = tick + 1
                            entry_report.update(approach_start_s=float(d.time),
                                                approach_references_rad=[r.tolist() for r in approach_refs])
                except (ValueError, RuntimeError) as exc:
                    failure = dict(kind="foot_reference_blocked", tick=tick + 1, time_s=float(d.time),
                                   phase=phase, reasons=[str(exc)])
                    break
            if phase == "depart" and approach_tick is None and (tick + 1 - depart_tick) * dt >= (2.2 if high_clearance else 1.5):
                failure = dict(kind="departure_timeout", tick=tick + 1, time_s=float(d.time), phase=phase)
                break

        arrays = {k: np.stack([r[k] for r in frames]) for k in frames[0]} if frames else {}
        report = dict(status=failure["kind"] if failure else "complete", failure=failure, wall_s=monotonic() - begin,
                      steps=len(frames), command_start_s=SETTLE, command_horizon_s=command.duration_s,
                      ramp_s=command.ramp_s, offsets_in_prior_spans=command.offsets,
                      bounded_target_delta_rad={k: float(v) for k, v in zip(motors.names, wanted-base) if v},
                      abs_motor_work_J=dict(total=float(work.sum()), arms=float(work[motors.arms].sum()),
                                            legs=float(work[motors.legs].sum())), entry=entry_report)
        if frames:
            report["peak_foot_slip_mps"] = arrays["foot_slip_mps"].max((0, 1)).tolist()
            report["peak_motor_ctrl_abs"] = float(np.abs(arrays["ctrl"]).max())
            arrays["peak_support_slip_mps"] = np.maximum.accumulate(arrays["foot_slip_mps"].max((1, 2)))
            p0, c0, l0 = baseline if baseline is not None else (arrays["qpos"][0, :3], arrays["com_xyz_m"][0], arrays["limb_xyz_m"][0])
            arrays["root_displacement_m"] = arrays["qpos"][:, :3] - p0
            arrays["com_displacement_m"] = arrays["com_xyz_m"] - c0
            arrays["limb_displacement_m"] = arrays["limb_xyz_m"] - l0
            report["trace_sha256"] = trace_digest(arrays)
        if len(frames) > n0:
            report["motion"] = motion_summary(arrays, n0, dt, not failure and moving is None)
            if moving is not None:
                unload = arrays["phase"] == phase_codes["unload"]
                audit = arrays["moving_pair_audit"][unload]
                gate_s = max_run(arrays["unload_gate"][n0:]) * dt
                clean_loads = audit[arrays["clean"][unload], :, 0]
                entry_report.update(minimum_clean_worst_epoch_load_N=float(clean_loads.max(1).min()) if clean_loads.size else None,
                                    minimum_observed_worst_epoch_load_N=float(audit[:, :, 0].max(1).min()),
                                    longest_unload_gate_s=gate_s,
                                    minimum_destination_gap_m=float(audit[:, :, 3].min()),
                                    peak_source_gap_m=float(audit[:, :, 2].max()),
                                    unload_gate_reached=bool(gate_s >= UNLOAD_S), transfer_qualified=transfer_passed)
                if depart_tick is not None and len(frames) > depart_tick:
                    q = arrays["limb_xyz_m"][depart_tick - 1:, moving]
                    entry_report.update(peak_clean_foot_site_travel_m=float(np.linalg.norm(q - q[0], axis=1)[
                        arrays["clean"][depart_tick - 1:]].max(initial=0.)),
                        peak_source_gap_after_lift_m=float(arrays["moving_pair_audit"][depart_tick:, :, 2].max()))
                report["status"] = failure["kind"] if failure else ("transfer_qualified" if transfer_passed else
                    "transfer_timeout" if attempt_step and depart_tick is not None else
                    "unload_gate_only" if entry_report["unload_gate_reached"] else "unload_timeout")
        return report, arrays


def max_run(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return int(np.max(edges[1::2] - edges[::2], initial=0))


def trace_digest(arrays):
    digest = hashlib.sha256()
    for key in sorted(arrays):
        digest.update(key.encode() + b"\0")
        digest.update(np.ascontiguousarray(arrays[key]).tobytes())
    return digest.hexdigest()


def motion_summary(arrays, start, dt, complete):
    command = slice(start, None)
    clean = arrays["clean"][command]
    calm = arrays["calm"][command]
    n = round(WINDOW / dt)
    report = dict(clean_command_s=float(clean.sum() * dt), final_window_calm=bool(len(clean) >= n and
                  (clean[-n:] & calm[-n:]).all()))
    for key in ("root", "com"):
        xyz = arrays[key + "_displacement_m"][command]
        distance = np.linalg.norm(xyz, axis=1)
        # An invalid terminal sample cannot inflate a clean excursion or qualify a trial.
        report[key] = dict(final_xyz_m=xyz[-1].tolist(), peak_clean_m=float(distance[clean].max(initial=0.)),
                           peak_clean_plus_x_m=float(xyz[clean, 0].max(initial=0.)),
                           peak_clean_plus_z_m=float(xyz[clean, 2].max(initial=0.)),
                           final_window_min_m=float(distance[-n:].min()) if len(clean) >= n else None,
                           targets={name: bool(complete and report["final_window_calm"] and
                                               np.all(distance[-n:] >= threshold))
                                    for name, threshold in MOTION_TARGETS_M.items()})
    report["peak_clean_limb_site_m"] = np.linalg.norm(arrays["limb_displacement_m"][command][clean],
                                                    axis=-1).max(axis=0, initial=0.).tolist()
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=("B", "C"), required=True)
    p.add_argument("--layout", choices=UNIFIED_LAYOUT_NAMES, default="compact_anchor")
    p.add_argument("--case", action="append", choices=CASES)
    p.add_argument("--offset", action="append", metavar="JOINT=SPANS", help="one custom stance command")
    p.add_argument("--ramp-s", type=float, default=1.5, help="custom reference goal ramp")
    p.add_argument("--duration-s", type=float, default=4.5, help="custom command horizon after settle")
    p.add_argument("--transfer-entry", action="append", choices=LABELS,
                   help="try measured entry/unload only, without release or lift")
    p.add_argument("--foot-transfer", action="append", choices=("LF", "RF"),
                   help="continue one unilateral foot move only after the entry and unload gates")
    p.add_argument("--high-clearance", action="store_true", help="lift above the destination before crossing")
    p.add_argument("--geometry", action="append", choices=UNIFIED_LAYOUT_NAMES,
                   help="additional geometry-only layouts; never stepped")
    p.add_argument("--transfer-feet-fraction", type=float, help="override the three-support nominal feet prior")
    p.add_argument("--unload-ramp-s", type=float, default=1., help="transfer feedforward blend duration")
    p.add_argument("--budget-s", type=float, default=12., help="wall-time cap per physical probe")
    p.add_argument("--out", type=Path, required=True, help="new directory under ignored outputs/")
    args = p.parse_args(argv)
    outputs = Path(__file__).resolve().parents[1] / "outputs"
    out = args.out.resolve()
    if out == outputs or not out.is_relative_to(outputs) or not out.parent.is_dir() or out.exists():
        p.error("--out must be a new directory under outputs with an existing parent")
    if (not 1. <= args.budget_s <= 30. or not 0. <= args.ramp_s <= 4. or not .5 <= args.duration_s <= 7.
            or not .5 <= args.unload_ramp_s <= 4.):
        p.error("invalid time bounds")
    if args.transfer_feet_fraction is not None and not .1 <= args.transfer_feet_fraction <= .95:
        p.error("invalid transfer nominal feet prior")
    if args.high_clearance and not args.foot_transfer:
        p.error("--high-clearance requires --foot-transfer")
    variant = Variant.BODY if args.variant == "B" else Variant.DIRECTIONAL
    probe = Probe(variant, args.layout)
    cases = {name: (CASES[name], None, None, False) for name in args.case or ()}
    if args.offset:
        try:
            offsets = {name: float(val) for name, val in (item.split("=", 1) for item in args.offset)}
        except ValueError:
            p.error("expected --offset JOINT=SPANS")
        if len(offsets) != len(args.offset) or any(n not in probe.motors.names or not -2. <= v <= 2.
                                                 for n, v in offsets.items()):
            p.error("invalid, duplicate, or outside +/-2 spans offset")
        cases["custom"] = (Command(offsets, args.ramp_s, args.duration_s), None, None, False)
    for limb in dict.fromkeys(args.transfer_entry or ()):
        i = LABELS.index(limb)
        fraction = args.transfer_feet_fraction or (.80 if i < 2 else .65)
        cases["entry-" + limb] = (Command(duration_s=max(3., args.unload_ramp_s + 1.)), i, fraction, False)
    for limb in dict.fromkeys(args.foot_transfer or ()):
        cases["step-" + limb] = (Command(duration_s=args.unload_ramp_s + 5.), LABELS.index(limb),
                                 args.transfer_feet_fraction or .65, True)
    if not cases:
        cases = {name: (case, None, None, False) for name, case in CASES.items()}

    out.mkdir()
    report = dict(schema="native_large_body_motion_v1", backend="MuJoCo Native CPU", mujoco=mujoco.__version__,
                  variant=variant.value, layout=args.layout, model_sha256=probe.cm.model_sha256,
                  preparation_failure=probe.prep.failure_reason, seed_qpos=probe.prep.qpos,
                  seed_motor_ff_Nm=probe.prep.torque_ff, dt_s=probe.dt, budget_s_per_trial=args.budget_s,
                  motor_order=probe.motors.names, limb_order=LABELS, epoch_order=EPOCHS,
                  moving_pair_audit_order=("source_load_N", "source_collision_magnitude_sum_N", "source_gap_m",
                                           "dest_gap_m", "source_manifold_rows", "dest_manifold_rows",
                                           "source_loaded_row_peak_slip_mps", "source_loaded_row_tread_valid",
                                           "target_assembled_touch", "target_loaded_row_tread_valid"),
                  transfer_trace_phase_order=("settle", "stance", "unload", "depart", "approach", "stabilize"),
                  motion_targets_m=MOTION_TARGETS_M, target_metric="3-D displacement from actual settled start",
                  target_dwell_s=WINDOW, calm_limits=CALM.tolist(), foot_slip_limit_mps=MAX_SLIP_SPEED,
                  geometry_scope="Hold-site offsets and optimistic segment radii only; no IK, ROM, clearance or support pass.",
                  trace_scope="Each row is a real Native solve endpoint. Digest covers numeric telemetry, not target_geom.",
                  geometry={}, trials={})
    for layout in dict.fromkeys([args.layout, *(args.geometry or [])]):
        candidate = probe if layout == args.layout else Probe(variant, layout)
        report["geometry"][layout] = dict(preparation_failure=candidate.prep.failure_reason, limbs=candidate.geometry())
    for name, (command, moving, fraction, attempt_step) in cases.items():
        trial, arrays = probe.trial(command, args.budget_s, moving=moving, feet_fraction=fraction,
                                    unload_ramp_s=args.unload_ramp_s, attempt_step=attempt_step,
                                    high_clearance=args.high_clearance and attempt_step)
        report["trials"][name] = trial
        if arrays:
            folder = out / name
            folder.mkdir()
            (folder / "model.xml").write_text(probe.cm.xml)
            if moving is not None:
                arrays["target_geom"] = np.asarray(probe.cm.native.geom(
                    probe.cm.hold_geoms[probe.cm.destinations[moving]]).name)
            np.savez_compressed(folder / "unified-trace.npz", **arrays)
            trial["trace"] = f"{name}/unified-trace.npz"
        (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(f"{name}: {trial['status']} ({trial.get('steps', 0)} ticks)", flush=True)
    print(out / "report.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
