#!/usr/bin/env python3
"""One C hand entry on Native CPU at 2 ms; JSON to stdout, no saved rollout.

Scope: exposed compact RH by default (wide and LH are explicit alternatives).
Measure a genuine loaded, calm entry, screen one destination pose on scratch
from that entry, and try one motor-only unload. Stop on a guard failure, at the unload
deadline, or immediately after one gated COMMAND release tick. No separation,
three-support dwell, target acquisition/loading, negative witness, backend
parity, policy, unseen layout, or transfer claim follows from this probe.

    CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 python -B scripts/probe_c_hand_release.py

Native MuJoCo 3.14.0 / e785003 receipt (RH, baseline body, 2 ms):
  compact: target +60 mm X / +40 mm Z, 18.85 mm clear at entry. Scratch IK
    had real assembled touch (-0.020 mm gap), facing cos ~1 and old palm gap
    +14.16 mm at zero velocity, without attempting a grip or loading it.
    H0 123.93 N; best clean worst-epoch unload 71.26 N vs gate 24.79 N.
    LF slip 10.035 mm/s at 1.106 s stopped unloading at endpoint/current.
  wide: target +120 mm X / +60 mm Z, 72.61 mm clear at entry. Fixed-root IK
    stalled; no geometry qualification. H0 122.09 N; best clean worst-epoch
    unload 66.92 N vs gate 24.42 N. LF slip 10.014 mm/s at 1.126 s stopped it.
  compact --slow: same entry, 2.5 s ramp instead of 1.1 s; same LF blocker
    at 1.740 s (10.019 mm/s), best clean 71.60 N against the same gate.
All three had zero gate dwell and no release request. For compact/wide the
minimum LH/RH cone margins above 30 N were +20.74/+11.70 and +21.34/+11.44 N
during unloading, respectively; both clocks stayed zero. These are misses of
the tested redistribution prior, not a directional rejection or proof of
infeasibility. The scratch target cone was not tested under load.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from boulder_v1.contact_geometry import Frame, canonical_geometry
from boulder_v1.motion_support import estimate_support_torques
from boulder_v1.schema import ClimberProfile, Limb
from boulder_v1.support import FORCE_TOLERANCE, MAX_SLIP_SPEED, MIN_FOOT_LOAD, MIN_NORMAL_ALIGNMENT
from boulder_v1.unified_body import Variant
from boulder_v1.unified_contact import build_contact_model
from boulder_v1.unified_layouts import make_unified_layout
from boulder_v1.unified_native import NativeContactEnv, ReleaseReason
from boulder_v1.unified_preparation import prepare_unified_source
from boulder_v1.whole_body_reference import solve_whole_body_reference
from qualify_unified_contact import MotorMap


CLEAR = .0002
SETTLE, ENTRY, UNLOAD = .60, .20, .10
CALM = np.array([.02, .05, .10])
EPOCHS = ("applied", "endpoint", "current")
LIMBS = tuple(Limb)


class AuditEnv(NativeContactEnv):
    """Collect raw contact data inside the owning solve, with its own qvel."""

    def __init__(self, cm, pose, hand):
        self.hand, self.audit = hand, {}
        super().__init__(cm, pose)

    def _measure(self, d, time_s, active_eq, qvel):
        e = super()._measure(d, time_s, active_eq, qvel)
        cm, m, i = self.contact_model, self.model, self.hand
        src, dst = cm.source[i], cm.destinations[i]
        raw_collision = 0.
        slip, normal, bad_tread = np.zeros(2), np.zeros(2), np.zeros(2, dtype=bool)
        wrench = np.empty(6)
        for j, c in enumerate(d.contact):
            if not self._assembled(d, j, c):
                continue
            geoms = {int(c.geom1), int(c.geom2)}
            if geoms == {cm.collision_geoms[i], cm.hold_geoms[src]}:
                mujoco.mj_contactForce(m, d, j, wrench)
                raw_collision += np.linalg.norm(wrench[:3])
            for k, h in enumerate(cm.source[2:]):
                shoe, ledge = cm.collision_geoms[k + 2], cm.hold_geoms[h]
                if geoms != {shoe, ledge}:
                    continue
                mujoco.mj_contactForce(m, d, j, wrench)
                if np.linalg.norm(wrench[:3]) <= FORCE_TOLERANCE:
                    continue
                n = c.frame[:3] * (1. if c.geom2 == shoe else -1.)
                v = self._pair_velocity(d, k + 2, h, c.pos, qvel)
                slip[k] = max(slip[k], np.linalg.norm(v - n * (v @ n)))
                sole = d.geom_xmat[cm.limb_geoms[k + 2]].reshape(3, 3)[:, 2]
                admissible = (-self.rules.max_penetration_m < c.dist <= 0. and c.dim == 3
                              and min(sole @ n, cm.foot_normals[h] @ n) >= MIN_NORMAL_ALIGNMENT
                              and np.sum(np.abs(wrench[1:3]) / np.maximum(c.friction[:2], 1e-12))
                              <= wrench[0] + FORCE_TOLERANCE)
                bad_tread[k] |= not admissible
                if admissible:
                    normal[k] += wrench[0]
        net = np.linalg.norm(e.load_world, axis=1)
        margin = e.force_aligned_N - cm.cone_cos[cm.source[:2]] * net
        gap = self._distance(d, i, dst)
        values = dict(equality_N=e.equality_N, net_N=net, signed_projection_N=e.force_aligned_N,
                      cone_margin_N=margin, source_collision_sum_N=float(raw_collision), foot_N=normal,
                      foot_slip_mps=slip, target_gap_m=float(gap), source_gap_m=float(self._distance(d, i, src)))
        if not all(np.all(np.isfinite(x)) for x in values.values()):
            raise RuntimeError("nonfinite audit measurements")
        self.audit[id(e)] = (values, bad_tread)
        return e


def destination_screen(env, hand):
    """One fixed-root endpoint from the live entry, never an executed reset."""
    cm, d, m = env.contact_model, env.data, env.model
    limb = LIMBS[hand]
    dst, src = map(int, (cm.destinations[hand], cm.source[hand]))
    site_src, site_dst = cm.hold_sites[hand, [src, dst]]
    delta = d.site_xpos[site_dst] - d.site_xpos[site_src]
    source_geom, dest_geom = map(int, cm.hold_geoms[[src, dst]])
    out = dict(site_delta_m=delta.tolist(), site_separation_m=float(np.linalg.norm(delta)),
               hold_to_hold_gap_m=float(mujoco.mj_geomDistance(m, d, source_geom, dest_geom, 1., None)),
               entry_palm_gap_m=float(env._distance(d, hand, dst)),
               target_base_capacity_N=float(cm.capacity[dst]),
               target_pull_world=(d.geom_xmat[dest_geom].reshape(3, 3) @ cm.pull_local[dst]).tolist(),
               target_cone_half_angle_deg=float(np.rad2deg(np.arccos(cm.cone_cos[dst]))))

    def frame(p, r):
        return Frame(tuple(p), tuple(map(tuple, r.reshape(3, 3))))

    supports = {l: frame(d.site_xpos[cm.limb_sites[i]],
                         d.site_xmat[cm.limb_sites[i]] if l.is_hand else d.geom_xmat[cm.limb_geoms[i]])
                for i, l in enumerate(LIMBS)}
    holds = dict(cm.layout.scene.start_configuration)
    holds[limb] = cm.hold_ids[dst]
    canonical = canonical_geometry(cm.layout.scene.region(holds[limb])).hand_frame
    goal = Frame(tuple(np.asarray(canonical.position) - .00002 * np.asarray(canonical.normal)), canonical.rotation)
    root = d.body("climber_root")
    waist = {n: float(d.joint(n).qpos[0]) for n in ("waist_yaw", "waist_pitch", "waist_roll")}
    try:
        ik = solve_whole_body_reference(m, cm.layout.scene, ClimberProfile("baseline"), d.qpos.copy(), holds,
                                        root_target=frame(root.xpos, root.xmat), waist_target=waist,
                                        hand_targets={limb: goal}, support_frames=supports,
                                        max_iterations=55, tolerance=2e-6)
    except ValueError as exc:
        return dict(out, ik_converged=False, ik_reason=str(exc))
    out.update(ik_converged=ik.converged, ik_reason=ik.reason, ik_iterations=ik.iterations)
    if not ik.converged:
        return out
    scratch = mujoco.MjData(m)
    scratch.qpos[:] = ik.qpos
    mujoco.mj_forward(m, scratch)
    if any(scratch.warning.number) or not np.isfinite(scratch.qacc).all():
        return dict(out, scratch_solve="invalid")
    candidate = env._candidate(scratch, hand, dst)  # zero velocity, no acquire or grip trial
    return dict(out, scratch_target_gap_m=float(env._distance(scratch, hand, dst)),
                scratch_source_gap_m=float(env._distance(scratch, hand, src)),
                scratch_assembled_touch=candidate is not None,
                scratch_alignment_cos=None if candidate is None else candidate.alignment,
                scratch_capture_geometry_at_zero_velocity=bool(candidate is not None and candidate.eligible))


def run(layout, hand, *, slow=False, toe=False):
    ramp_s, limit_s = (2.5, 3.) if slow else (1.10, 2.)
    if toe:
        from boulder_v1.c_goal_tasks import build_fixture
        cm, fixture = build_fixture(layout, "baseline")
    else:
        cm = build_contact_model(make_unified_layout(layout), Variant.DIRECTIONAL, timestep=.002)
    src, dst = cm.source, cm.destinations[hand]
    report = dict(revision="e785003", backend="native_cpu", mujoco=mujoco.__version__, variant=cm.variant.value,
                  profile=cm.profile.name, model_sha256=cm.model_sha256, layout=layout, hand=LIMBS[hand].value, shoe=cm.shoe,
                  source_map=[cm.hold_ids[h] for h in src], destination=cm.hold_ids[dst],
                  dt_s=.002, settle_s=SETTLE, entry_dwell_s=ENTRY, unload_dwell_s=UNLOAD,
                  unload_limit_s=limit_s, unload_ramp_s=ramp_s, clearance_m=CLEAR,
                  controller="fixed source impedance + smoothstep blend to three-support motor FF prior",
                  nominal_feet_fraction=.8, motor_reserve_fraction=.1,
                  direction_min_net_N=cm.rules.cone_min_load, direction_patience_s=cm.rules.directional_patience_s,
                  source_cone_half_angle_deg=np.rad2deg(np.arccos(cm.cone_cos[src[:2]])).tolist(),
                  source_pull_local=cm.pull_local[src[:2]].tolist(), release_commanded=False)
    if np.any(src < 0) or len(set(src)) != 4 or dst in src or cm.eq_lookup[hand, dst] < 0:
        return dict(report, outcome="entry_rejected", reason="illegal source or destination map")
    if toe:
        qpos, torque = fixture["seed_qpos"], fixture["feedforward_tau"]
    else:
        prep = prepare_unified_source(cm)
        if prep.failure_reason:
            return dict(report, outcome="entry_rejected", reason=prep.failure_reason)
        qpos, torque = prep.qpos, prep.torque_ff
    env = AuditEnv(cm, qpos, hand)
    d, m, dt = env.data, env.model, env.dt
    motors = MotorMap.from_model(m)
    base, ff = np.asarray(qpos)[motors.qadr], np.asarray(torque)
    allow = {frozenset((g, cm.hold_geoms[h])) for g, h in zip(cm.collision_geoms, src)}
    report.update(entry_provenance="prepare_unified_source; both real source acquisitions; continuous motor hold",
                  motor_names=motors.names, initial_motor_ff_Nm=ff.tolist())
    root = int(m.joint("root").dofadr[0])
    n0, entry_n, unload_n, limit = (round(s / dt) for s in (SETTLE, ENTRY, UNLOAD, limit_s))
    baseline, samples, streak, best, work = [], {}, 0, 0, np.zeros(m.nu)
    best_load = None
    h0 = goal_ff = None

    def speeds():
        return np.array([np.linalg.norm(d.qvel[root:root + 3]), np.linalg.norm(d.qvel[root + 3:root + 6]),
                         np.max(np.abs(d.qvel[motors.vadr]))])

    def finish(outcome, **fields):
        return dict(report, **fields, outcome=outcome, elapsed_s=float(d.time),
                    longest_unload_dwell_s=best * dt, best_guard_clean_unload_tick=best_load,
                    phase_measurement_ranges=samples, work_abs_J=dict(total=float(work.sum()),
                    arm=float(work[motors.arms].sum()), leg=float(work[motors.legs].sum())),
                    terminal_hand_holds=[cm.hold_ids[h] if h >= 0 else None for h in env.telemetry.hand_hold],
                    terminal_foot_support=[bool(env.telemetry.foot_support[k, h]) for k, h in enumerate(src[2:])])

    for tick in range(n0 + limit + 1):
        release = streak == unload_n
        if tick == n0:
            h0 = float(np.mean(baseline)) if len(baseline) == entry_n else None
            if h0 is None or h0 <= 5.:
                return finish("entry_rejected", reason="no loaded 0.20 s entry", baseline_H0_N=h0)
            report.update(baseline_H0_N=h0, destination_screen=destination_screen(env, hand))
            retained = dict(cm.layout.scene.start_configuration)
            del retained[LIMBS[hand]]
            try:
                allocation = estimate_support_torques(m, cm.layout.scene, ClimberProfile("baseline"),
                                                      d.qpos.copy(), retained, allocation_mode="constrained",
                                                      motor_reserve_fraction=.1, nominal_feet_fraction=.8)
            except ValueError as exc:
                return finish("allocation_blocked", reason=str(exc))
            goal_ff = np.array([allocation["torques_Nm"][n] for n in motors.names])
            report["three_support_motor_ff_prior_Nm"] = goal_ff.tolist()
        if tick == n0 + limit and not release:
            return finish("unload_timeout", reason="no continuous 0.10 s under both load gates")
        phase = "release_tick" if release else "unload" if tick >= n0 else "entry" if tick >= n0 - entry_n else "settle"
        u = np.clip((tick - n0) * dt / ramp_s, 0., 1.)
        torque = ff if goal_ff is None else ff + u*u*(3. - 2.*u) * (goal_ff - ff)
        # A release tick, if allowed, uses the same last motor control request.
        if not release:
            ctrl = np.clip((torque + motors.kp * (base - d.qpos[motors.qadr])
                            - motors.kd * d.qvel[motors.vadr]) / motors.gear, *m.actuator_ctrlrange.T)
        intent = np.full(2, int(tick == 0))
        if release:
            intent[hand] = -1
            report["release_commanded"] = True
        speed_pre, q_pre, v_pre = speeds(), d.qpos[motors.qadr].copy(), d.qvel[motors.vadr].copy()
        stamina_pre = env.stamina.copy()
        env.audit.clear()
        try:
            step = env.step(ctrl, intent, src[:2])
        except (ValueError, RuntimeError) as exc:
            return finish("operational_abort", phase=phase, tick=tick + 1, reason=str(exc))
        work += np.abs(ctrl * motors.gear * v_pre) * dt
        reasons, failures_at_epoch = {}, {}
        demands, collisions, gates, clearances = [], [], [], []
        if tick == 0:
            report["source_acquired"] = step.acquired.tolist()
            if not step.acquired.all():
                return finish("entry_rejected", tick=1, trial_reason=[ReleaseReason(int(x)).name for x in step.trial_reason])
        expected = np.zeros(2, dtype=int)
        if release:
            expected[hand] = ReleaseReason.COMMAND
        if not np.array_equal(step.release_reason, expected):
            reasons["release"] = [ReleaseReason(int(x)).name for x in step.release_reason]
        if np.any(d.qfrc_applied) or np.any(d.xfrc_applied) or np.any(d.qfrc_actuator[root:root + 6]):
            reasons["actuation"] = ["nonmotor actuation"]
        for name, e in zip(EPOCHS, (step.applied, step.endpoint, step.current)):
            vals, bad_tread = env.audit[id(e)]
            demand = np.maximum(vals["equality_N"], vals["net_N"])
            # The owner checks applied with the fatigue-adjusted stamina. Endpoint
            # inspection also starts from the pre-tick clocks; use the stricter
            # of the two stamina predictions for this extra witness guard.
            cap = cm.capacity[src[:2]] * np.minimum(step.stamina, np.maximum(
                0., stamina_pre - dt * cm.rules.fatigue_rate * (demand / cm.capacity[src[:2]])**2))
            gate = min(.2 * h0, .1 * cap[hand]) if h0 is not None else None
            vals = dict(vals, capacity_N=cap, capacity_headroom_N=cap-demand,
                        violation_s=step.violation_s, cooldown_s=step.cooldown_s)
            above = vals["net_N"] > cm.rules.cone_min_load
            for k in range(2):
                if above[k]:
                    vals[f"hand_{k}_enforced_cone_margin_N"] = vals["cone_margin_N"][k]
            for key, val in vals.items():
                spans = samples.setdefault(phase, {})
                lo, hi = spans.get(key, (val, val))
                spans[key] = [np.minimum(lo, val).tolist(), np.maximum(hi, val).tolist()]
            issues = []
            for k in range(2):
                if release and k == hand:
                    if e.hand_hold[k] >= 0:
                        issues.append(f"{LIMBS[k].value}:still linked")
                elif e.hand_hold[k] != src[k] or not e.grip_valid[k] or demand[k] > cap[k]:
                    issues.append(f"{LIMBS[k].value}:link/structure/capacity")
                h = src[k + 2]
                if vals["foot_slip_mps"][k] > MAX_SLIP_SPEED:
                    issues.append(f"{LIMBS[k + 2].value}:loaded slip")
                if bad_tread[k] or vals["foot_N"][k] <= MIN_FOOT_LOAD:
                    issues.append(f"{LIMBS[k + 2].value}:tread/load")
                if not e.foot_support[k, h]:
                    issues.append(f"{LIMBS[k + 2].value}:owner support false")
            issues.extend("unexpected load:" + "/".join(m.geom(g).name for g in sorted(pair))
                          for pair in sorted(e.loaded_pairs - allow, key=sorted))
            if vals["target_gap_m"] <= CLEAR or e.manifold_count[hand, dst] != 0:
                issues.append("selected target not clear")
            q = q_pre if name == "applied" else d.qpos[motors.qadr]
            if not np.isfinite(q).all() or np.any(np.maximum(motors.limits[:, 0]-q, q-motors.limits[:, 1]) > 1e-6):
                issues.append("hinge ROM/nonfinite position")
            if issues:
                reasons[name] = issues
                failures_at_epoch[name] = {key: np.asarray(val).tolist() for key, val in vals.items()}
            demands.append(float(demand[hand]))
            collisions.append(vals["source_collision_sum_N"])
            gates.append(gate)
            clearances.append(float(vals["source_gap_m"]))
        speed = np.maximum(speed_pre, speeds())
        if not np.isfinite(speed).all():
            return finish("operational_abort", phase=phase, tick=tick + 1, reason="nonfinite velocity")
        if phase == "entry" and np.any(speed > CALM):
            reasons["calm"] = speed.tolist()
        if reasons:
            return finish("physical_failure", phase=phase, tick=tick + 1, failures=reasons,
                          failure_epoch_measurements=failures_at_epoch)
        if phase == "entry":
            baseline.append(float(np.mean(demands)))
        elif phase == "unload":
            sample = dict(tick=tick + 1, time_s=float(d.time), per_epoch_demand_N=demands,
                          per_epoch_gate_N=gates, per_epoch_collision_sum_N=collisions)
            if best_load is None or max(demands) < max(best_load["per_epoch_demand_N"]):
                best_load = sample
            streak = streak + 1 if all(x <= g and c <= 5. for x, g, c in zip(demands, gates, collisions)) else 0
            best = max(streak, best)
            if streak == unload_n:
                report["unload_gate_earned_at_s"] = float(d.time)
        elif release:
            return finish("command_release_tick_only", release_reason=[ReleaseReason(int(x)).name for x in step.release_reason],
                          release_tick_source_gap_m=clearances,
                          release_tick_source_manifolds=[int(e.manifold_count[hand, src[hand]])
                                                        for e in (step.applied, step.endpoint, step.current)])
    raise AssertionError("missing bounded terminal decision")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", choices=("compact_anchor", "wide"), default="compact_anchor")
    parser.add_argument("--hand", choices=("LH", "RH"), default="RH")
    parser.add_argument("--slow", action="store_true", help="2.5 s ramp in a 3 s unload window")
    parser.add_argument("--toe", action="store_true", help="Use the admitted compact Toe-v1 plant and prior")
    args = parser.parse_args()
    if args.toe and args.layout != "compact_anchor":
        parser.error("Toe-v1 hand release only has a prepared compact entry")
    print(json.dumps(run(args.layout, ("LH", "RH").index(args.hand), slow=args.slow, toe=args.toe), indent=2, allow_nan=False))
