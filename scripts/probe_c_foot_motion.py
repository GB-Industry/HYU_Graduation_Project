#!/usr/bin/env python3
"""Cold-start Native CPU C right-foot motion away from a proven landing hover."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic

import mujoco
import numpy as np

if __package__:
    from . import probe_c_landing as landing
    from . import probe_c_transfer_clearance as clearance
    from . import probe_large_body_motion as native
else:
    import probe_c_landing as landing
    import probe_c_transfer_clearance as clearance
    import probe_large_body_motion as native

from boulder_v1.c_landing_seed import prepare_c_landing
from boulder_v1.goal_motor import FrameGoal, GoalMotor
from boulder_v1.support import MAX_SLIP_SPEED
from boulder_v1.unified_body import Variant
from boulder_v1.unified_native import ReleaseReason


RF = landing.RF
PHASES = ("admit", "move", "dwell")
# Lateral, along tread, outward normal. Negative lateral reverses toward the
# source side, but the goal is deliberately behind/above the holds, not on one.
CASES = {
    "elevation": (0., -.014, .132),
    "reverse-inboard": (-.130, -.080, .085),
    "lateral-outboard": (.130, -.035, .040),
    # Stop short of the long reversal's LF slip at the end of the sweep.
    "reverse-short": (-.113, -.055, .065),
}
ADMIT_LIMIT_S, RAMP_S, MOVE_LIMIT_S = 2., 3., 5.
WALL_LIMIT_S = 22.
LARGE_M, GOAL_TOL_M = .100, .010


class MotionEnv(native.EntryAuditEnv):
    def __init__(self, cm, pose, moving_geoms):
        self.motion = {}
        self.moving_geoms = moving_geoms
        self.jp = np.empty((3, cm.native.nv))
        self.witness = np.empty((2, 3))
        super().__init__(cm, pose, RF)

    def _measure(self, d, time_s, active_eq, qvel):
        e = super()._measure(d, time_s, active_eq, qvel)
        cm = self.contact_model
        shoe, tread = int(cm.limb_geoms[RF]), int(cm.hold_geoms[cm.destinations[RF]])
        sole, rot = landing.sole_center(self.model, d, shoe)
        mujoco.mj_jac(self.model, d, self.jp, None, sole, int(cm.limb_bodies[RF]))
        mujoco.mj_geomDistance(self.model, d, shoe, tread, 1., self.witness.ravel())
        witness_velocity = landing.point_velocity(self.model, d, int(cm.limb_bodies[RF]),
                                                  int(self.model.geom_bodyid[tread]), *self.witness, qvel)
        manifolds = sorted({tuple(sorted((c.geom1, c.geom2))) for c in d.contact
                            if c.geom1 in self.moving_geoms or c.geom2 in self.moving_geoms})
        self.motion[id(e)] = (sole, rot.copy(), self.jp @ qvel, manifolds, witness_velocity)
        return e


def run(probe, seed, delta_tread, *, ramp_s=RAMP_S, goal_motor=False):
    started = monotonic()
    deadline = started + WALL_LIMIT_S
    cm, motors, dt = probe.cm, probe.motors, probe.dt
    screen = clearance.Clearance(probe)
    moving_geoms = {g for g, b in enumerate(cm.native.geom_bodyid) if b in screen.leg_bodies}
    env = MotionEnv(cm, seed.qpos, moving_geoms)
    m, d = env.model, env.data
    motor = GoalMotor(m) if goal_motor else None
    qadr, vadr = motors.qadr, motors.vadr
    base = seed.qpos[qadr].copy()
    ref, rate = base.copy(), np.zeros(m.nu)
    required = {i: int(h) for i, h in enumerate(cm.source) if i != RF}
    allowed = {native.pair(cm, i, h) for i, h in required.items()}
    dst = int(cm.destinations[RF])
    feet = native.FEET, [cm.source[2], dst]
    hover = seed.tread_origin + seed.tread_rotation @ (landing.TREAD_OFFSET_M + (0., 0., landing.HOVER_M))
    chord = seed.tread_rotation @ np.asarray(delta_tread)
    axis = chord / np.linalg.norm(chord)
    phase, entry, dwell, best_dwell = "admit", 0, 0, 0
    origin = motion_start = None
    rows = []
    result = dict(status="simulated_budget", admitted=False, large_motion_qualified=False,
                  controller="measured_goal_motor_v1" if goal_motor else "local_leg_baseline",
                  move_ramp_s=ramp_s, goal_profile="cubic_smoothstep_v1",
                  transfer_qualified=False, landing_commanded=False, landing_qualified=False,
                  admission_goal_world_m=hover.tolist(),
                  travel_goal_delta_tread_m=list(delta_tread), travel_goal_delta_world_m=chord.tolist(),
                  cold_reset=dict(time_s=d.time, qpos=d.qpos.tolist(), qvel=d.qvel.tolist(),
                                  active_equalities=int(d.eq_active.sum()), stamina=env.stamina.tolist()))

    for tick in range(round((ADMIT_LIMIT_S + MOVE_LIMIT_S) / dt)):
        if monotonic() >= deadline:
            result.update(status="wall_budget", failure=dict(phase=phase, next_tick=tick + 1, time_s=d.time))
            break
        age = 0. if motion_start is None else d.time - motion_start
        if phase == "move" and age >= ramp_s - 1e-12:
            phase = "dwell"
        target = hover if origin is None else origin + native.smooth(age / ramp_s) * chord
        wanted = base.copy()
        intent = np.full(2, int(tick == 0), dtype=int)
        ff = seed.prior + native.smooth(d.time / landing.PRELOAD_RAMP_S) * (seed.torque - seed.prior)
        pre_v, pre_speed = d.qvel.copy(), native.speed(d, motors)
        env.audit.clear()
        env.motion.clear()
        try:
            if tick:
                sole, rot = landing.sole_center(m, d, cm.limb_geoms[RF])
                if motor is not None and phase != "admit":
                    wanted = motor.target(d,base,[FrameGoal(int(cm.limb_bodies[RF]),sole,sole+2.*(target-sole),
                                                          rot,seed.tread_rotation)],motors=screen.leg,posture_weight=0.)
                else:
                    delta = screen.delta(d, sole, rot, target, seed.tread_rotation)
                    wanted[screen.leg] = d.qpos[screen.qa] + np.clip(2. * delta, -.08, .08)
            if motor is not None and phase != "admit":
                ref,rate,goal_ctrl = motor.command(d,ref,rate,wanted,ff)
            else:
                ref, rate = native.reference_tick(ref, rate, wanted, motors.limits, dt)
            if phase != "admit":
                coast = screen.coast(d.qpos, pre_v)
                ray = []
                for fraction in (.25, .5, 1.):
                    pose = d.qpos.copy()
                    pose[screen.qa] += fraction * (ref[screen.leg] - pose[screen.qa])
                    ray.append(dict(fraction=fraction, **screen.sample(pose)))
                if not all(clearance.clear(sample) for sample in coast + ray):
                    margin = np.minimum(d.qpos[qadr] - motors.limits[:, 0], motors.limits[:, 1] - d.qpos[qadr])
                    nearest = int(np.argmin(margin))
                    result.update(status="lookahead_stop", failure=dict(phase=phase, next_tick=tick + 1,
                                  time_s=d.time, coast=coast, command_ray=ray,
                                  nearest_live_motor_ROM=dict(joint=motors.names[nearest], margin_rad=margin[nearest],
                                                              velocity_rad_s=pre_v[vadr[nearest]])))
                    break
            raw = (ff + motors.kp * (ref - d.qpos[qadr]) - motors.kd * pre_v[vadr]) / motors.gear
            ctrl = goal_ctrl if motor is not None and phase != "admit" else np.clip(raw, *m.actuator_ctrlrange.T)
            step = env.step(ctrl, intent, cm.source[:2])
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            result.update(status="operational_abort", failure=dict(phase=phase, tick=tick + 1, reason=str(exc)))
            break

        epochs = (step.applied, step.endpoint, step.current)
        issues = native.guard(env, step, motors, required, allowed)
        if tick == 0 and not step.acquired.all():
            issues["capture"] = [f"{native.LABELS[i]}:{ReleaseReason(int(step.trial_reason[i])).name}"
                                 for i in range(2) if not step.acquired[i]]
        audit = np.stack([env.audit[id(e)] for e in epochs])
        motions = [env.motion[id(e)] for e in epochs]
        gaps = audit[:, 2:4]
        centers = np.stack([x[0] for x in motions])
        velocities = np.stack([x[2] for x in motions])
        witness_velocities = np.stack([x[4] for x in motions])
        velocity_norm = np.linalg.norm(velocities, axis=1)
        angles = np.array([np.linalg.norm(landing.rotation_error(x[1], seed.tread_rotation)) for x in motions])
        errors = np.linalg.norm(centers - target, axis=1)
        for name, a, motion in zip(native.EPOCHS, audit, motions):
            violations = []
            for label, gap, count in zip(("source", "destination"), a[2:4], a[4:6]):
                if gap <= native.CLEAR_M or count:
                    violations.append(f"RF:{label}_clearance/manifold")
            violations.extend("moving_leg_manifold:" + "/".join(m.geom(g).name for g in p) for p in motion[3])
            if violations:
                issues.setdefault(name, []).extend(violations)
        calm = bool((np.maximum(pre_speed, native.speed(d, motors)) <= native.CALM).all())
        clocks_clear = not step.violation_s.any()
        projection = np.zeros(3) if origin is None else (centers - origin) @ axis
        if phase == "admit":
            tangents = ((centers - hover) @ seed.tread_rotation)[:, :2]
            # The landing gate uses the closest point, not the sole center.
            witness_speeds = np.linalg.norm(witness_velocities, axis=1)
            ready = (calm and clocks_clear and (witness_speeds <= landing.HOVER_SPEED_MPS).all()
                     and (np.abs(gaps[:, 1] - landing.HOVER_M) <= landing.HOVER_TOL_M).all()
                     and (np.linalg.norm(tangents, axis=1) <= landing.CENTER_TOL_M).all()
                     and (angles <= landing.ALIGN_RAD).all())
        else:
            ready = (calm and clocks_clear and (velocity_norm <= landing.HOVER_SPEED_MPS).all()
                     and (errors <= GOAL_TOL_M).all() and (projection >= LARGE_M).all())
        cur = step.current
        torque = d.qfrc_actuator[vadr].copy()
        rows.append(dict(time=d.time, epoch_time_s=[e.time_s for e in epochs], phase=PHASES.index(phase),
                         qpos=d.qpos.copy(), qvel=d.qvel.copy(), anchors=m.eq_data.copy(), eq_active=d.eq_active.copy(),
                         ctrl=ctrl, ref_rad=ref.copy(), rate_rad_s=rate.copy(), intent=intent, grip_target=cm.source[:2],
                         motor_torque_Nm=torque, motor_abs_work_J=np.abs(torque * pre_v[vadr]) * dt,
                         ctrl_saturated=raw != ctrl, clean=not issues, calm=calm, ready=ready,
                         stamina=step.stamina.copy(), violation_s=step.violation_s.copy(), cooldown_s=step.cooldown_s.copy(),
                         acquired=step.acquired.copy(), trial_reason=step.trial_reason.copy(), release_reason=step.release_reason.copy(),
                         hand_hold=[e.hand_hold for e in epochs], grip_valid=[e.grip_valid for e in epochs],
                         hand_equality_N=[e.equality_N for e in epochs], hand_net_on_hold_N=[e.load_world for e in epochs],
                         hand_cone_margin_N=[e.force_aligned_N - cm.cone_cos[cm.source[:2]] * np.linalg.norm(e.load_world, axis=1)
                                             for e in epochs],
                         foot_support=[e.foot_support[feet[0]-2, feet[1]] for e in epochs],
                         foot_N=[e.contacts.normal_N[feet] for e in epochs], foot_slip_mps=[e.contacts.slip_mps[feet] for e in epochs],
                         foot_bands_N=cur.contacts.regions_N[feet], force_world_N=np.vstack((-cur.load_world, cur.collision_world[feet])),
                         moving_pair_audit=audit, moving_leg_manifold_pairs=[len(x[3]) for x in motions],
                         sole_xyz_m=centers, sole_velocity_world_mps=velocities, sole_rotation_error_rad=angles,
                         destination_witness_velocity_world_mps=witness_velocities,
                         projection_m=projection, goal_xyz_m=target, goal_error_m=errors,
                         root_motor_generalized_force=d.qfrc_actuator[:6].copy(), com_xyz_m=d.subtree_com[probe.root].copy(),
                         limb_xyz_m=d.site_xpos[cm.limb_sites].copy()))
        if issues:
            result.update(status="physical_guard_stop", failure=dict(phase=phase, tick=tick + 1, time_s=d.time,
                          issues=issues, retained_lf_slip_mps=[e.contacts.slip_mps[feet][0] for e in epochs],
                          retained_lf_load_N=[e.contacts.normal_N[feet][0] for e in epochs],
                          rf_source_destination_gaps_m=gaps.tolist()))
            break
        if phase == "admit":
            entry = entry + 1 if ready else 0
            if entry >= round(native.ENTRY_S / dt) and d.time >= landing.PRELOAD_RAMP_S + native.ENTRY_S - 1e-12:
                origin, motion_start, phase = centers[2].copy(), float(d.time), "move"
                result.update(admitted=True, admission_s=motion_start, admission_row=tick,
                              admitted_sole_world_m=origin.tolist(), final_goal_world_m=(origin + chord).tolist(),
                              admission_destination_gap_range_m=[min(np.min(row["moving_pair_audit"][:, 3])
                                                                         for row in rows[-round(native.ENTRY_S / dt):]),
                                                                 max(np.max(row["moving_pair_audit"][:, 3])
                                                                     for row in rows[-round(native.ENTRY_S / dt):])])
            elif d.time >= ADMIT_LIMIT_S - 1e-12:
                result.update(status="admission_timeout", failure=dict(phase=phase, time_s=d.time,
                              calm=calm, clocks_clear=clocks_clear, hover_gaps_m=gaps.tolist(),
                              sole_speeds_mps=velocity_norm.tolist(), entry_streak_s=entry * dt))
                break
        else:
            dwell = dwell + 1 if phase == "dwell" and ready else 0
            best_dwell = max(best_dwell, dwell)
            if dwell >= round(native.WINDOW / dt):
                window = rows[-dwell:]
                result.update(status="detached_motion_qualified", large_motion_qualified=True,
                              dwell_min_projection_m=min(np.min(row["projection_m"]) for row in window),
                              dwell_max_goal_error_m=max(np.max(row["goal_error_m"]) for row in window),
                              dwell_max_sole_speed_mps=max(np.linalg.norm(row["sole_velocity_world_mps"], axis=1).max()
                                                           for row in window),
                               qualified_s=d.time, qualification_elapsed_s=d.time - motion_start)
                break
            if d.time - motion_start >= MOVE_LIMIT_S - 1e-12:
                result.update(status="motion_timeout", failure=dict(phase=phase, time_s=d.time,
                              goal_error_m=errors.tolist(), projection_m=projection.tolist(),
                              sole_speeds_mps=velocity_norm.tolist(), calm=calm, clocks_clear=clocks_clear))
                break

    arrays = {key: np.stack([row[key] for row in rows]) for key in rows[0]} if rows else {}
    result.update(steps=len(rows), wall_s=monotonic() - started, longest_clean_dwell_s=best_dwell * dt)
    if rows:
        clean = arrays["clean"]
        result.update(absolute_motor_work_J=float(arrays["motor_abs_work_J"].sum()))
        if clean.any():
            result.update(last_clean_s=float(arrays["time"][clean][-1]),
                          minimum_clean_pair_gaps_m=arrays["moving_pair_audit"][clean, :, 2:4].min(axis=(0, 1)).tolist(),
                          peak_clean_lf_slip_mps=float(arrays["foot_slip_mps"][clean, :, 0].max()),
                          min_clean_hand_cone_margin_N=arrays["hand_cone_margin_N"][clean].min(axis=(0, 1)).tolist())
        if origin is not None:
            moved = clean & (arrays["time"] >= motion_start)
            displacement = arrays["sole_xyz_m"][moved, 2] - origin
            result["motion_elapsed_s"] = float(arrays["time"][-1] - motion_start)
            result.update(peak_clean_displacement_m=float(np.linalg.norm(displacement, axis=1).max()),
                          peak_clean_projection_m=float(arrays["projection_m"][moved, 2].max()),
                          clean_world_delta_min_max_m=[displacement.min(axis=0).tolist(), displacement.max(axis=0).tolist()],
                          last_clean_world_delta_m=displacement[-1].tolist(),
                          clean_endpoint_path_m=float(np.linalg.norm(np.diff(displacement, axis=0), axis=1).sum()))
            flown = clean & (arrays["phase"] != PHASES.index("admit"))
            if flown.any():
                result["peak_clean_sole_speed_mps"] = float(np.linalg.norm(
                    arrays["sole_velocity_world_mps"][flown], axis=2).max())
                final_error = np.linalg.norm(arrays["sole_xyz_m"] - (origin + chord), axis=2)
                within = flown & (final_error.max(axis=1) <= GOAL_TOL_M)
                if within.any():
                    result["first_within_final_goal_s"] = float(arrays["time"][within][0] - motion_start)
    return result, arrays


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="fresh output directory; refuses overwrite")
    parser.add_argument("--case", choices=CASES, help="run one fixed case instead of the full catalog")
    parser.add_argument("--ramp-s", type=float, default=RAMP_S,
                        help=f"detached goal ramp in simulated seconds (default: {RAMP_S:g})")
    parser.add_argument("--goal-motor", action="store_true", help="Use reusable goal motor after the same hover admission")
    args = parser.parse_args(argv)
    max_ramp = MOVE_LIMIT_S - native.WINDOW
    if not .8 <= args.ramp_s <= max_ramp:
        parser.error(f"--ramp-s must be between 0.8 and {max_ramp:g} seconds")
    case_order = [args.case] if args.case else list(CASES)
    args.out.mkdir()
    probe = native.Probe(Variant.DIRECTIONAL, "asymmetric_high_step")
    seed = prepare_c_landing(probe.cm)
    report = dict(schema="native_c_foot_motion_v1", backend="MuJoCo Native CPU", mujoco=mujoco.__version__,
                  layout=probe.cm.layout.name, variant=probe.cm.variant.value, model_sha256=probe.cm.model_sha256,
                  dt_s=probe.dt, phases=PHASES, epochs=native.EPOCHS, motor_order=probe.motors.names,
                  hold_order=probe.cm.hold_ids, moving_pair_audit_columns=landing.AUDIT_COLUMNS,
                  foot_order=("LF retained source", "RF destination"), tread_origin_world_m=seed.tread_origin.tolist(),
                  tread_rotation_to_world=seed.tread_rotation.tolist(),
                  admission_s=native.ENTRY_S, admission_limit_s=ADMIT_LIMIT_S, move_ramp_s=args.ramp_s,
                  goal_profile="cubic_smoothstep_v1",
                  move_limit_s=MOVE_LIMIT_S, wall_limit_s_per_case=WALL_LIMIT_S, clear_m=native.CLEAR_M,
                  support_slip_limit_mps=MAX_SLIP_SPEED, dwell_s=native.WINDOW, projected_travel_gate_m=LARGE_M,
                  calm_articulation_limits=native.CALM.tolist(), dwell_goal_tolerance_m=GOAL_TOL_M,
                  dwell_sole_speed_limit_mps=landing.HOVER_SPEED_MPS,
                  trace_convention="One row per completed live interval, including first failed tick. qpos/qvel/anchors are "
                                   "current endpoints. Contact and sole telemetry keep applied/endpoint/current epochs.",
                  case_order=case_order, attempts={})
    write_json(args.out / "report.json", report)
    for name in case_order:
        result, arrays = run(probe, seed, CASES[name], ramp_s=args.ramp_s, goal_motor=args.goal_motor)
        events = [result["failure"]] if "failure" in result else []
        landing.save_trial(args.out / name, probe.cm, result, arrays, events, moving=RF)
        write_json(args.out / name / "result.json", result)
        report["attempts"][name] = result
        write_json(args.out / "report.json", report)
        print(f"{name}: {result['status']}; peak clean displacement={result.get('peak_clean_displacement_m')} m", flush=True)


if __name__ == "__main__":
    main()
