#!/usr/bin/env python3
"""Bounded Native CPU stance controls on prepared B compact. JSON to stdout only."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from boulder_v1.support import MAX_SLIP_SPEED, MIN_FOOT_LOAD
from boulder_v1.unified_body import Variant
from boulder_v1.unified_contact import build_contact_model
from boulder_v1.unified_layouts import make_unified_layout
from boulder_v1.unified_native import NativeContactEnv, ReleaseReason
from boulder_v1.unified_preparation import prepare_unified_source
if __package__:
    from .qualify_unified_contact import MotorMap
else:
    from qualify_unified_contact import MotorMap


SETTLE, COMMAND, WINDOW = .6, 3., .5
CALM = np.array([.02, .05, .10])
UNLOAD = .20
ROM_TOL = 1e-6
# CPU transcription of the whole_body_joint_residual_v1 action mapping.
SPANS = dict(waist=.28, shoulder=.24, elbow=.28, wrist=.28, forearm=.35,
             hip=.28, knee=.28, ankle=.42)
AXES = ("waist_yaw", "waist_pitch", "waist_roll", "left_hip_pitch", "left_hip_roll",
        "left_hip_yaw", "left_knee", "left_ankle_pitch", "left_ankle_roll", "left_elbow",
        "left_forearm_twist")
SIDES = ("left", "right")
# The signed controls identify hip pitch and knee as the strongest clean
# unload channels. The knee also opposes the hip's fore/aft root drift.
FIXED = tuple({f"{s}_hip_pitch": .75, f"{s}_knee": .60} for s in SIDES)
CONDITIONS = {"B-compact": (Variant.BODY, "compact_anchor"), "B-wide": (Variant.BODY, "wide"),
              "C-compact": (Variant.DIRECTIONAL, "compact_anchor")}


def reference_tick(ref, rate, wanted, limits, dt):
    """NumPy equivalent of gpu_env.motor_reference with the stance position command."""
    a = 2. * dt

    def brake(distance):
        distance = np.maximum(0., distance)
        ticks = np.maximum(1., np.ceil((np.sqrt(1. + 8. * distance / (a * dt)) - 1.) / 2.))
        return (distance / dt + a * ticks * (ticks - 1.) / 2.) / ticks

    lo = np.maximum(np.maximum(-.5, rate - a), -brake(ref - limits[:, 0]))
    hi = np.minimum(np.minimum(.5, rate + a), brake(limits[:, 1] - ref))
    if np.any(lo > hi + ROM_TOL):
        raise ValueError("reference braking envelope infeasible")
    rate = np.clip(.5 * np.clip(8. * (wanted - ref), -1., 1.), np.minimum(lo, hi), hi)
    return ref + dt * rate, rate


def longest(mask):
    starts_ends = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return max(zip(starts_ends[::2], starts_ends[1::2]), key=lambda z: z[1] - z[0], default=(0, 0))


class Probe:
    def __init__(self, condition):
        variant, layout = CONDITIONS[condition]
        self.cm = build_contact_model(make_unified_layout(layout), variant)
        self.prep = prepare_unified_source(self.cm)
        self.motors = MotorMap.from_model(self.cm.native)
        if len(self.motors.names) != 27:
            raise ValueError("expected 27 stance motors")
        self.span = np.array([SPANS[n.removeprefix("left_").removeprefix("right_").split("_")[0]]
                              for n in self.motors.names])
        self.src = self.cm.source
        self.foot = (np.arange(2, 4), self.src[2:])
        self.allowed = {frozenset((g, self.cm.hold_geoms[h])) for g, h in zip(self.cm.limb_geoms, self.src)}
        self.root = self.cm.native.body("climber_root").id
        self.bw = float(self.cm.native.body_subtreemass[self.root] * np.linalg.norm(self.cm.native.opt.gravity))
        self.dt = float(self.cm.native.opt.timestep)

    def action(self, sparse):
        action = np.zeros(30)
        for name, value in sparse.items():
            action[self.motors.names.index(name)] = value
        if not np.isfinite(action).all() or np.any(np.abs(action) > 1.):
            raise ValueError("nonfinite or out-of-range residual")
        return action

    def run(self, sparse):
        action = self.action(sparse)
        if self.prep.failure_reason or self.prep.qpos is None or self.prep.torque_ff is None:
            raise ValueError(f"source preparation: {self.prep.failure_reason}")
        env = NativeContactEnv(self.cm, self.prep.qpos)
        d, m, motors = env.data, env.model, self.motors
        dt, src, foot = self.dt, self.src, self.foot
        base = np.asarray(self.prep.qpos)[motors.qadr]
        ff = np.asarray(self.prep.torque_ff)
        wanted = np.clip(base + action[:27] * self.span, *motors.limits.T)
        ref, rate = base.copy(), np.zeros(m.nu)
        settle, steps = round(SETTLE / dt), round(COMMAND / dt)
        zero, acquire = np.zeros(2, dtype=int), np.ones(2, dtype=int)
        rows, failure, start, start_digest = [], None, None, None
        dig = hashlib.sha256()

        def speeds():
            return np.array([np.linalg.norm(d.qvel[:3]), np.linalg.norm(d.qvel[3:6]),
                             np.max(np.abs(d.qvel[motors.vadr]))])

        for tick in range(settle + steps):
            speed_pre = speeds()
            try:
                if tick >= settle:
                    ref, rate = reference_tick(ref, rate, wanted, motors.limits, dt)
                raw = (ff + motors.kp * (ref - d.qpos[motors.qadr]) - motors.kd * d.qvel[motors.vadr]) / motors.gear
                ctrl = np.clip(raw, *m.actuator_ctrlrange.T)
                r = env.step(ctrl, acquire if tick == 0 else zero, src[:2])
            except (RuntimeError, ValueError) as exc:
                failure = dict(step=tick + 1, phase="settle" if tick < settle else "command",
                               kind="operational_abort", reasons=[str(exc)])
                break
            epochs = (r.applied, r.endpoint, r.current)
            reasons = set()
            if tick == 0 and not r.acquired.all():
                reasons.add("capture:" + ",".join(ReleaseReason(int(x)).name for x in r.trial_reason))
            reasons.update("release:" + ReleaseReason(int(x)).name for x in r.release_reason if x)
            if np.any(d.qpos[motors.qadr] < motors.limits[:, 0] - ROM_TOL) or np.any(
                    d.qpos[motors.qadr] > motors.limits[:, 1] + ROM_TOL):
                reasons.add("ROM")
            if np.any(d.qfrc_applied) or np.any(d.xfrc_applied) or np.any(d.qfrc_actuator[:6]):
                reasons.add("nonmotor_actuation")
            for e in epochs:
                for i, side in enumerate(SIDES):
                    if e.hand_hold[i] != src[i] or not e.grip_valid[i]:
                        reasons.add(f"{side}_hand")
                    if not e.foot_support[i, src[2+i]]:
                        reasons.add(f"{side}_foot")
                if e.loaded_pairs - self.allowed:
                    reasons.add("unexpected_loaded_pair")
            slip = np.stack([e.contacts.slip_mps[foot] for e in epochs])
            if np.any(slip > MAX_SLIP_SPEED):
                reasons.add("slip")
            normal = np.stack([e.contacts.normal_N[foot] for e in epochs])
            tangent = np.stack([e.contacts.tangent_N[foot] for e in epochs])
            hand = np.stack([np.linalg.norm(e.load_world, axis=1) for e in epochs])
            reactions = np.stack([np.vstack((-e.load_world, e.collision_world[foot])) for e in epochs])
            speed = np.maximum(speed_pre, speeds())
            if reasons:
                failure = dict(step=tick + 1, phase="settle" if tick < settle else "command",
                               kind="guard_failure", reasons=sorted(reasons), peak_slip_mps=slip.max(0).tolist(),
                               foot_N_range=[normal.min(0).tolist(), normal.max(0).tolist()])
            for value in (d.qpos, d.qvel, ctrl, env.stamina, normal, slip, reactions):
                dig.update(np.asarray(value, dtype="<f8").tobytes())
            if tick == settle - 1:
                start = dict(root_xyz_m=d.qpos[:3].copy(), com_xyz_m=d.subtree_com[self.root].copy(),
                             foot_N=normal[-1], speed=speed, stamina=env.stamina.copy())
                start_digest = dig.hexdigest()
            if tick >= settle:
                rows.append(dict(root_xyz_m=d.qpos[:3].copy(), com_xyz_m=d.subtree_com[self.root].copy(),
                                 joint_deg=np.rad2deg(d.qpos[motors.qadr]), foot_N=normal,
                                 foot_tangent_N=tangent, hand_N=hand, reaction_z_N=reactions[:, :, 2],
                                 net_reaction_minus_weight_N=reactions.sum(1) + self.bw * m.opt.gravity / np.linalg.norm(m.opt.gravity),
                                 slip_mps=slip, speed=speed, ctrl_util=np.max(np.abs(ctrl) / m.actuator_ctrlrange[:, 1]),
                                 clipped=int(np.count_nonzero(raw != ctrl)), stamina=env.stamina.copy(),
                                 clean=not reasons))
            if failure:
                break
        return dict(action=action.tolist(), sparse_action=sparse, target_offset_deg=np.rad2deg(wanted-base).tolist(),
                    start=start, settle_digest=start_digest,
                    rows={k: np.array([r[k] for r in rows]) for k in rows[0]} if rows else {},
                    failure=failure, completed=len(rows) == steps and not failure, digest=dig.hexdigest())

    def summarize(self, trial, neutral):
        data, dt = trial["rows"], self.dt
        report = {k: v for k, v in trial.items() if k != "rows"}
        if trial["start"]:
            report["start"] = {k: v.tolist() for k, v in trial["start"].items()}
        if not data:
            return report
        n = len(data["speed"])
        has_neutral = neutral["completed"] and trial["settle_digest"] == neutral["settle_digest"]
        report["matched_neutral"] = has_neutral
        b = neutral["rows"]
        calm = (data["speed"] <= CALM).all(1) & data["clean"]
        full = dict(command_s=n * dt, clean_s=np.count_nonzero(data["clean"]) * dt,
                    peak_foot_slip_mps=data["slip_mps"].max((0, 1)).tolist(),
                    max_ctrl_util=float(data["ctrl_util"].max()), clipped_motor_ticks=int(data["clipped"].sum()))
        a, z = longest(calm)
        full["longest_calm_supported_s"] = (z-a)*dt
        report["full"] = full

        def measures(a, z):
            sl = slice(a, z)
            fields = ("foot_N", "foot_tangent_N", "hand_N", "reaction_z_N", "net_reaction_minus_weight_N")
            out = dict(command_interval_s=[a * dt, z * dt], duration_s=(z-a)*dt,
                       peak_speed=data["speed"][sl].max(0).tolist(),
                       peak_foot_slip_mps=data["slip_mps"][sl].max((0, 1)).tolist())
            for k in fields:
                v = data[k][sl]
                out[k] = dict(mean=v.mean((0, 1)).tolist(), min=v.min((0, 1)).tolist(), max=v.max((0, 1)).tolist())
            out["terminal_root_xyz_m"] = data["root_xyz_m"][z-1].tolist()
            out["terminal_com_xyz_m"] = data["com_xyz_m"][z-1].tolist()
            if has_neutral:
                for k in ("root_xyz_m", "com_xyz_m", "joint_deg"):
                    delta = data[k][sl] - b[k][sl]
                    out[k + "_delta_vs_neutral"] = dict(mean=delta.mean(0).tolist(), final=delta[-1].tolist(),
                                                         peak_abs=np.abs(delta).max(0).tolist())
                for k in fields:
                    out[k]["delta_mean_vs_neutral"] = (data[k][sl] - b[k][sl]).mean((0, 1)).tolist()
                out["foot_slip_delta_from_neutral_peak_mps"] = (data["slip_mps"][sl].max((0, 1)) -
                                                                b["slip_mps"][sl].max((0, 1))).tolist()
            return out

        report["observed"] = measures(0, n)
        if trial["completed"]:
            report["last_half_second"] = measures(n - round(WINDOW/dt), n)
        report["unloading"] = {}
        if has_neutral and np.all(trial["start"]["foot_N"] > MIN_FOOT_LOAD):
            # Strictly >20% at all three epochs relative to BOTH baselines.
            matched = 1. - data["foot_N"] / b["foot_N"][:n]
            settled = 1. - data["foot_N"] / trial["start"]["foot_N"]
            for i, side in enumerate(SIDES):
                vs_matched, vs_settled = matched[:, :, i].min(1), settled[:, :, i].min(1)
                unload = np.minimum(vs_matched, vs_settled)
                a, z = longest(calm & (unload > UNLOAD))
                record = dict(passed=bool(trial["completed"] and (z-a)*dt >= WINDOW),
                              longest_calm_supported_s=(z-a)*dt,
                              peak_calm_supported_fraction=float(unload[calm].max()) if calm.any() else None)
                if trial["completed"]:
                    record["last_half_second_min_fraction"] = float(unload[-round(WINDOW/dt):].min())
                if z > a:
                    record["min_fraction_vs_matched_neutral"] = float(vs_matched[a:z].min())
                    record["min_fraction_vs_settled_start"] = float(vs_settled[a:z].min())
                    record["window"] = measures(a, z)
                report["unloading"][side] = record
        return report

    def metadata(self):
        return dict(variant=self.cm.variant.value, layout=self.cm.layout.name, model_sha256=self.cm.model_sha256,
                    preparation_failure=self.prep.failure_reason, source_holds=[self.cm.hold_ids[h] for h in self.src],
                    qpos_seed=self.prep.qpos, torque_ff_Nm=self.prep.torque_ff, dt_s=self.dt, bodyweight_N=self.bw,
                    action_order=[*self.motors.names, "left_grip", "right_grip", "allocator_bias"],
                    motor_span_rad=self.span.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--also", action="append", choices=("B-wide", "C-compact"), default=[])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fixed-only", action="store_true", help="skip the signed one-channel controls")
    mode.add_argument("--command", action="append", metavar="JOINT=VALUE",
                        help="test one explicit sparse action instead of the default control set")
    args = parser.parse_args()
    primary = Probe("B-compact")
    if primary.prep.failure_reason:
        parser.exit(1, f"B-compact source preparation failed: {primary.prep.failure_reason}\n")
    try:
        custom = dict((name, float(value)) for name, value in (item.split("=", 1) for item in args.command or []))
        primary.action(custom)
    except (ValueError, TypeError) as exc:
        parser.error(str(exc))
    singles = [] if args.fixed_only or args.command else [{axis: sign} for axis in AXES for sign in (-1., 1.)]
    commands = [custom] if args.command else [*FIXED, *singles]
    reference = primary.run({})
    controls = [primary.summarize(primary.run(cmd), reference) for cmd in commands] if reference["completed"] else []
    records = {"B-compact": dict(**primary.metadata(), neutral=primary.summarize(reference, reference), controls=controls)}

    winners = {}
    for side in SIDES:
        passing = [r for r in controls if r.get("unloading", {}).get(side, {}).get("passed")]
        if passing:
            best = max(passing, key=lambda r: (r["unloading"][side]["longest_calm_supported_s"],
                                              r["unloading"][side]["min_fraction_vs_matched_neutral"]))
            repeat = primary.run(best["sparse_action"])
            winners[side] = dict(sparse_action=best["sparse_action"], action=best["action"],
                                 unloading=best["unloading"][side],
                                 exact_repeat=repeat["completed"] and repeat["digest"] == best["digest"])
    reference_repeat = primary.run({})
    records["B-compact"]["neutral_exact_repeat"] = reference_repeat["digest"] == reference["digest"]

    for key in dict.fromkeys(args.also):
        probe = Probe(key)
        log = records[key] = probe.metadata()
        if probe.prep.failure_reason:
            continue
        neutral = probe.run({})
        log["neutral"] = probe.summarize(neutral, neutral)
        replay = list({tuple(r["sparse_action"].items()): r["sparse_action"] for r in winners.values()}.values())
        if args.command and not replay:
            replay = [custom]
        if neutral["completed"]:
            log["controls"] = [probe.summarize(probe.run(cmd), neutral) for cmd in replay]

    report = dict(schema="native_stance_authority_v1", backend="MuJoCo Native CPU", mujoco=mujoco.__version__,
                  scope="Prepared four-contact stance only. Motor residuals; no allocator, root force, or foot attachments. "
                        "Both native hands acquire on the first settle tick; then all grip intents maintain. "
                        "A failed guard stops the run and cannot qualify a witness. This is not GPU/route qualification.",
                  settle_s=SETTLE, command_s=COMMAND, foot_order=SIDES, hand_order=SIDES,
                  reaction_order=("left_hand", "right_hand", "left_foot", "right_foot"),
                  speed_order=("root_linear_mps", "root_angular_radps", "max_hinge_radps"),
                  slip_note="Reported slip is Native ContactSample.slip_mps; the support bit also checks loaded-row slip.",
                  calm_limits=CALM.tolist(), slip_limit_mps=MAX_SLIP_SPEED, support_load_gt_N=MIN_FOOT_LOAD,
                  unload_gt_fraction=UNLOAD, unload_min_s=WINDOW, fixed_unload_commands=winners, conditions=records)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if reference["completed"] and records["B-compact"]["neutral_exact_repeat"] and all(
        v["exact_repeat"] for v in winners.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
