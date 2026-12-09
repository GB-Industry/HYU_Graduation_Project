#!/usr/bin/env python3
"""Replay the archived loaded case 420 success and matched controls on Warp; no training."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_ROOT = ROOT.parent / "boulder_prototype-c-release/outputs/c-release-user/loaded/release_loaded"
ARCHIVE_RUN = ARCHIVE_ROOT / "100k/frozen-dev/000001/cli/evals/20261208T041323Z-e9fa4dc5e5d8"
OUTPUT_ROOT = ROOT / "outputs/c-release-case420"
CASE, WORLD, WORLDS, WIDTH, SEED = 420, 22, 24, 31, 3101
EPOCHS = ("applied", "endpoint", "current")
GROUPS = {"hinges": tuple(range(27)), "grips": (27, 28), "depth": (29,), "rate": (30,),
          "clock-depth": (29, 30), "rf-hinges": tuple(range(19, 25))}


def load_json(path):
    return json.loads(path.read_text())


def dump_json(path, payload):
    with path.open("x") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
        f.write("\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def install_rows(env, jax, jp, np):
    """Sample original constraint rows at key events and every 20 ms."""
    from boulder_v1.support import FORCE_TOLERANCE, MAX_SLIP_SPEED, MIN_NORMAL_ALIGNMENT

    owner, cm = env.owner, env.cm
    original_step, original_frames, original_obs = owner._step_impl, env._frames, env._observations
    geom_names = [cm.native.geom(i).name for i in range(cm.native.ngeom)]
    foot_holds = jp.asarray([env.targets[2], env.source, env.destination])
    foot_limbs = jp.asarray([2, 3, 3])
    pair_names = ("retained_lf", "rf_source", "rf_destination")
    epochs, measured = [], []
    context = dict(label=None, rows=[])
    prior = None
    limit = 48

    def step(s, *args):
        nonlocal prior
        prior = s.data
        epochs.clear()
        return original_step(s, *args)

    def inspect(phase, d, e):
        p, w, row, valid, sign, match, other = owner._rows(d)
        eligible = (jp.arange(len(w)) < p.nacon.reshape(-1)[0]) & (w == WORLD)
        idx = jp.nonzero(eligible, size=limit, fill_value=0)[0]
        geom = p.contact__geom[idx]
        dim, address = p.contact__dim[idx], p.contact__efc_address[idx]
        forces = p.efc__force[WORLD, jp.clip(address, 0, p.efc__force.shape[1] - 1)]
        guard_forces = p.efc__force[WORLD, jp.clip(row[idx, None] + jp.arange(4), 0, p.efc__force.shape[1]-1)]
        fn = jp.where(dim == 1, guard_forces[:, 0], guard_forces.sum(1))
        frame, point, gap = p.contact__frame[idx], p.contact__pos[idx], p.contact__dist[idx]
        limbs = owner.eff[foot_limbs]
        normal = frame[:, None, 0, :] * sign[idx[:, None], foot_limbs, None]
        pair = match[idx[:, None], foot_limbs] & (other[idx[:, None], foot_limbs] == owner.holds[foot_holds])
        vel = owner._velocity(d, prior.qvel if phase == "applied" else d.qvel, WORLD,
                              owner.body[limbs], owner.body[other[idx[:, None], foot_limbs]],
                              point[:, None, :], point[:, None, :])
        vn = (vel * normal).sum(2)
        slip = jp.linalg.norm(vel - vn[..., None] * normal, axis=-1)
        rot = d.geom_xmat[WORLD, limbs]
        local = jp.einsum("fji,cfj->cfi", rot, point[:, None, :] - d.geom_xpos[WORLD, limbs])
        sole_dot = (normal * rot[:, :, 2]).sum(2)
        tread_dot = (normal * cm.foot_normals[foot_holds]).sum(2)
        # This is the directional owner's pyramid test, not a circular friction cone.
        mu = p.contact__friction[idx, :2]
        ft = jp.where((dim == 3)[:, None], mu * (guard_forces[:, ::2] - guard_forces[:, 1::2]), 0.)
        cone = (jp.abs(ft) / jp.maximum(mu, 1e-12)).sum(1) <= fn + FORCE_TOLERANCE
        tread = ((sole_dot >= MIN_NORMAL_ALIGNMENT) & (tread_dot >= MIN_NORMAL_ALIGNMENT) &
                 jp.asarray(cm.stepable)[foot_holds] & cone[:, None])
        touch = (gap <= 0.) & (gap > -cm.rules.max_penetration_m) & (fn > 0.)
        epochs.append(dict(solve_time_s=(prior.time if phase == "applied" else d.time)[WORLD],
            loaded_other=e.loaded_other[WORLD], bad=e.bad[WORLD], grip_valid=e.grip_valid[WORLD],
            hand_hold=e.hand_hold[WORLD], retained_lf_support=e.foot_support[WORLD, 0, env.targets[2]],
            retained_lf_slip_mps=e.contacts.slip_mps[WORLD, 2, env.targets[2]],
            collision_norm_N=jp.linalg.norm(e.collision_world[WORLD], axis=-1), release=e.landing[WORLD],
            manifolds=e.manifold_count[WORLD, 3, jp.asarray([env.source, env.destination])],
            nacon=p.nacon.reshape(-1)[0], nefc=p.nefc[WORLD], count=eligible.sum(),
            index=idx, geom=geom, dim=dim, address=address, forces=forces, fn=fn, frame=frame,
            point=point, dist=gap, friction=p.contact__friction[idx], valid=valid[idx], pair=pair,
            local=local, normal=normal, normal_speed=vn, slip=slip, sole_dot=sole_dot,
            tread_dot=tread_dot, cone=cone, touch=touch, tread=tread))

    def emit(tick, time, reason, source_ok, dest_ok, stable, solved):
        tick = int(tick)
        time = float(time)
        if context["rows"] and tick <= context["rows"][-1]["tick"]:
            return
        event = dict(variant=context["label"], tick=tick, interval_end_physics_s=time,
                     frame_reason=int(reason), stable_ticks=int(stable),
                     source_allowed=bool(source_ok), destination_allowed=bool(dest_ok), epochs={})
        for phase, e in zip(EPOCHS, solved, strict=True):
            count = int(e["count"])
            if count > limit:
                raise RuntimeError(f"{count} contact rows exceeds capture capacity {limit}")
            values = {k: np.asarray(e[k]).tolist() for k in (
                "solve_time_s", "loaded_other", "bad", "grip_valid", "hand_hold", "retained_lf_support",
                "retained_lf_slip_mps", "collision_norm_N", "release", "manifolds", "nacon", "nefc")}
            values["rows"] = rows = []
            for i in range(count):
                ids = e["geom"][i].tolist()
                dim = int(e["dim"][i])
                width = 1 if dim == 1 else 2 * (dim - 1)
                addresses = np.asarray(e["address"][i][:width])
                active = (addresses >= 0) & (addresses < values["nefc"])
                row = dict(index=int(e["index"][i]), geom_ids=ids, pair=[geom_names[x] if x >= 0 else None for x in ids],
                           point_world_m=e["point"][i].tolist(), separation_m=float(e["dist"][i]),
                           contact_frame_world=e["frame"][i].tolist(), dim=dim, friction=e["friction"][i].tolist(),
                           efc_address=addresses.tolist(),
                           efc_force=[float(f) if ok else None for f, ok in zip(e["forces"][i], active)],
                           normal_N=float(e["fn"][i]) if bool(e["valid"][i]) and active.all() else None)
                for j in np.flatnonzero(e["pair"][i]):
                    row.update(foot_pair=pair_names[j], shoe_local_m=e["local"][i, j].tolist(),
                               normal_on_shoe_world=e["normal"][i, j].tolist(),
                               normal_speed_mps=float(e["normal_speed"][i, j]),
                               slip_mps=float(e["slip"][i, j]), sole_cos=float(e["sole_dot"][i, j]),
                               tread_cos=float(e["tread_dot"][i, j]), cone_ok=bool(e["cone"][i]),
                               touch_ok=bool(e["touch"][i]), tread_ok=bool(e["tread"][i, j]),
                               slip_ok=bool(e["slip"][i, j] <= MAX_SLIP_SPEED))
                rows.append(row)
            event["epochs"][phase] = values
        context["rows"].append(event)

    def frames(state, result, source_ok, dest_ok):
        result_frames = original_frames(state, result, source_ok, dest_ok)
        assert len(epochs) == len(EPOCHS)
        measured[:] = [state.data.time[WORLD], result_frames[0][WORLD], source_ok[WORLD], dest_ok[WORLD],
                       result_frames[1][:, WORLD, 0], result_frames[2][:, WORLD, 0], result_frames[3][:, WORLD, 0]]
        return result_frames

    def observations(state, epoch, ref, rate, ticks, stable_all, task):
        time, reason, source_ok, dest_ok, loads, gaps, man = measured
        tick, stable = ticks[WORLD], stable_all[WORLD]
        # The phase edge, the first/last dwell tick, and raw frame vetoes are not decimated.
        boundary = (task.phase[WORLD] == 1) & (task.lift[WORLD] == 0.)
        seated = (gaps <= .0002) | (man > 0)
        # Include source-gap/manifold boundaries and possible task-code-5 intervals.
        departure = (man.min() != man.max()) | (seated.any() != seated.all())
        task_veto = ((task.phase[WORLD] == 0) & ~seated.all()) | (
            (task.phase[WORLD] == 1) & ((loads.max() >= .2 * task.f0[WORLD]) | (task.separated[WORLD] & (stable == 0))))
        keep = ((tick == 1) | (tick % 10 == 0) | (tick == env.max_ticks) | (reason != 0) | boundary |
                departure | task_veto | (stable == 1) | (stable == round(.20 / env.dt) + 1))
        solved = tuple(epochs)

        def capture():
            jax.debug.callback(emit, tick, time, reason, source_ok, dest_ok, stable, solved, ordered=True)
            return jp.int32(0)

        jax.lax.cond(keep, capture, lambda: jp.int32(0))
        return original_obs(state, epoch, ref, rate, ticks, stable_all, task)

    owner._step_impl, owner._inspect_step, env._frames = step, inspect, frames
    env._observations = observations
    env._step_jit = jax.jit(env._step)
    return context


def replay(archive, output):
    import jax
    import jax.numpy as jp
    import numpy as np

    from boulder_v1 import gpu_learning as learner
    from boulder_v1.c_release_env import CReleaseEnv
    from boulder_v1.c_release_fixture import build_c_release_fixture
    from boulder_v1.contact_curriculum import INTEGRATION_FIELDS
    from boulder_v1 import c_release_env, c_release_fixture, unified_gpu
    from scripts import unified_learning_worker as worker

    if jax.default_backend() != "gpu":
        raise RuntimeError("Replay requires the real Warp GPU backend")
    recipe = load_json(archive / "run.json")["config"]
    archived_env = load_json(archive / "environment.json")
    archived_profiles = load_json(archive / "evaluation.json")
    expected = dict(nworld=WORLDS, seed=42, operation="evaluate", unified_layout="c_release_high_step",
                    unified_variant="directional-v1",
                    whole_body=dict(task="release", goal_family="release_loaded", eval_bank="development", distribution="fixed"))
    if any(recipe.get(k) != v for k, v in expected.items()):
        raise ValueError("Not the expected archived 24-world loaded development evaluation")
    archive_rows = {p["profile"]["label"]: next(r for r in p["rows"] if r["world"] == WORLD) for p in archived_profiles}
    if any(row["reset_case"] != CASE for row in archive_rows.values()) or not archive_rows["gaussian-3101"]["success"]:
        raise ValueError("Archive does not contain the world-22 Gaussian 3101 success")
    source = {}
    with zipfile.ZipFile(archive / "source.zip") as z:
        for mod in (c_release_env, c_release_fixture, unified_gpu, worker, learner):
            live = Path(mod.__file__)
            key, = (k for k in z.namelist() if k.endswith("/" + live.name))
            reference = z.read(key)
            source[key] = dict(file=str(live), archive_sha256=hashlib.sha256(reference).hexdigest(), live_sha256=sha(live))
            if source[key]["archive_sha256"] != source[key]["live_sha256"]:
                raise ValueError(f"Source differs from archive for {key}; use the historical source tree via PYTHONPATH")

    raw_ckpt = Path(recipe["checkpoint"])
    if raw_ckpt.exists():
        folder = raw_ckpt.resolve(strict=True)
    else:
        ckpt_parts, archive_parts = raw_ckpt.parts, archive.parts
        if "release_loaded" not in ckpt_parts or "release_loaded" not in archive_parts:
            raise FileNotFoundError(f"Cannot locate or relocate archived checkpoint: {raw_ckpt}")
        ckpt_idx = len(ckpt_parts) - 1 - ckpt_parts[::-1].index("release_loaded")
        arch_idx = len(archive_parts) - 1 - archive_parts[::-1].index("release_loaded")
        loaded_root = Path(*archive_parts[:arch_idx + 1])
        folder = loaded_root.joinpath(*ckpt_parts[ckpt_idx + 1:]).resolve(strict=True)
    manifest = load_json(folder / "manifest.json")
    if manifest["state_sha256"] != recipe["checkpoint_state_sha256"] or any(
            p["checkpoint"]["state_sha256"] != manifest["state_sha256"] for p in archived_profiles):
        raise ValueError("Checkpoint pin differs from archived evaluation")
    policy, cfg, _ = learner.load_checkpoint(folder, expected_contracts=manifest["contracts"])
    fixture = build_c_release_fixture()
    env = CReleaseEnv(fixture, WORLDS, family="release_loaded", eval_bank="development", seed=recipe["seed"])
    xml = fixture.cm.xml.encode()
    if (archive / "model.xml").read_bytes() != xml:
        raise ValueError("Compiled model XML differs from the archive")
    live = json.loads(json.dumps(env.contracts))
    for name in ("action", "observation", "model_abi", "profile", "environment"):
        if live[name] != archived_env["contracts"][name]:
            raise ValueError(f"Archived evaluation {name} contract mismatch")
    initial = env.initial()
    cases = np.asarray(initial.task.case)
    if bool(initial.operational_abort.any()) or cases.tolist() != [r["reset_case"] for r in archived_profiles[0]["rows"]]:
        raise RuntimeError("Admission/ordered lane cohort mismatch")
    d = initial.dynamics.data
    np.savez_compressed(output / "initial.npz", **{k: np.asarray(getattr(d, k)) for k in INTEGRATION_FIELDS},
                        **{k: np.asarray(getattr(initial.dynamics, k)) for k in initial.dynamics._fields[1:]},
                        **{f"task_{k}": np.asarray(getattr(initial.task, k)) for k in initial.task._fields},
                        obs=initial.obs, reference=initial.reference, reference_rate=initial.rate,
                        stats_count=policy.stats.count, stats_mean=policy.stats.mean, stats_m2=policy.stats.m2)
    (output / "model.xml").write_bytes(xml)
    print(f"World {WORLD} / case {CASE} admitted: {float(initial.task.initial_load[WORLD]):.6f} N", flush=True)

    # Keep every other world unchanged, along with all 24 action draws and the archived RNG splitting.
    def advance(state, policy, key, mode, keep, noise_keep, *, masked):
        key, draw = jax.random.split(key)
        actions = tuple(lambda m=m: worker._evaluation_action(jax, jp, learner, policy, state.obs, cfg, m, draw)
                        for m in worker._EVAL_MODES)
        actions += (lambda: jp.broadcast_to(env.positive_action, (WORLDS, WIDTH)),
                    lambda: jp.zeros((WORLDS, WIDTH)))
        proposed = jax.lax.switch(mode, actions)
        action = proposed
        if masked:
            mean, _, _ = learner.actor_critic(policy.params, learner.normalize(policy.stats, state.obs), cfg.actor_mean_bound)
            modified = jp.where(noise_keep, proposed[WORLD], jp.tanh(mean[WORLD]))
            action = proposed.at[WORLD].set(jp.where(keep, modified, 0.))
        applied = jp.where(state.done[:, None], 0., action)
        return env.step(state, applied), key, proposed, applied

    plain = jax.jit(lambda *args: advance(*args, masked=False))
    masked = jax.jit(lambda *args: advance(*args, masked=True))
    direct = [(p["profile"]["label"], p["profile"]["mode"], p["profile"].get("seed", 0), (), ()) for p in archived_profiles]
    modes = (*worker._EVAL_MODES, *worker._WITNESS_MODES)
    variants = direct + [("zero-feedback", "neutral", 0, (), ())]
    for group, indices in GROUPS.items():
        variants.append((f"zero-{group}", "gaussian", SEED, indices, ()))
        if group != "rf-hinges":
            complement = tuple(i for i in range(WIDTH) if i not in indices)
            variants.append((f"only-{group}", "gaussian", SEED, complement, ()))
            variants.append((f"noise-only-{group}", "gaussian", SEED, (), complement))

    def frame(s):
        d = s.dynamics.data
        return jax.device_get(dict(qpos=d.qpos[WORLD], qvel=d.qvel[WORLD], ctrl=d.ctrl[WORLD],
            time_s=d.time[WORLD], obs=s.obs[WORLD], reference=s.reference[WORLD], reference_rate=s.rate[WORLD],
            tick=s.ticks[WORLD], stable_ticks=s.stable_ticks[WORLD], done=s.done[WORLD], failure=s.failure[WORLD],
            success=s.success[WORLD], reward=s.reward[WORLD], elapsed=s.elapsed[WORLD], metrics=s.episode_metrics[WORLD],
            **{f"task_{k}": getattr(s.task, k)[WORLD] for k in s.task._fields}))

    def rollout(spec, context=None, stream=None):
        label, mode, seed, zero, noise_zero = spec
        state, key = initial, jax.random.PRNGKey(seed)
        selected = modes.index(mode)
        keep, noise_keep = ~np.isin(np.arange(WIDTH), zero), ~np.isin(np.arange(WIDTH), noise_zero)
        frames, proposed_actions, applied_actions = [frame(state)], [], []
        if context is not None:
            context.update(label=label, rows=[])
        for _ in range(env.horizon_steps):
            state, key, proposed, applied = (masked if zero or noise_zero else plain)(state, policy, key, selected, keep, noise_keep)
            proposed_actions.append(np.asarray(proposed[WORLD]))
            applied_actions.append(np.asarray(applied[WORLD]))
            frames.append(frame(state))
            if bool(state.operational_abort.any()):
                raise RuntimeError(f"Operational abort in {label}")
            if bool(frames[-1]["done"]):
                break
        jax.effects_barrier()
        if not bool(frames[-1]["done"]):
            raise RuntimeError(f"Incomplete bounded profile {label}")
        end = frames[-1]
        metrics = dict(zip(env.metric_names, end["metrics"].tolist(), strict=True))
        row = dict(label=label, mode=mode, seed=seed, zero_coordinates=zero, noise_zero_coordinates=noise_zero,
                   success=bool(end["success"]), failure=int(end["failure"]), decisions=len(frames)-1,
                   ticks=int(end["tick"]), elapsed_s=int(end["tick"]) * env.dt, physics_s=float(end["time_s"]),
                   metrics=metrics, return_sum=sum(float(x["reward"]) for x in frames[1:]))
        arrays = {k: np.stack([f[k] for f in frames]) for k in frames[0]}
        arrays.update(proposed_action=np.stack(proposed_actions), applied_action=np.stack(applied_actions))
        if context is not None:
            # Other worlds still live can cause the owner to solve a discarded interval after our lane finishes.
            ticks = [t for t in context["rows"] if t["tick"] <= row["ticks"]]
            terminal = ticks[-1] if ticks and ticks[-1]["tick"] == row["ticks"] else None
            if (row["success"] or row["failure"] in (1, 2)) and terminal is None:
                raise RuntimeError(f"Missing terminal solve for {label} at tick {row['ticks']}")
            first_clear = next((t for t in ticks if t["stable_ticks"] == 1), None)
            for sample in ticks:
                stream.write(json.dumps(sample, allow_nan=False, separators=(",", ":")) + "\n")
            row.update(first_clear_tick=first_clear["tick"] if first_clear else None,
                       first_frame_guard_tick=next((t["tick"] for t in ticks if t["frame_reason"]), None),
                       terminal_solves=terminal, captured_intervals=len(ticks))
            np.savez_compressed(output / f"{label}.npz", **arrays)
            print(f"{label}: {'PASS' if row['success'] else row['failure']} @ {row['elapsed_s']:.3f} s; "
                  f"peak slip {metrics['peak_foot_slip_mps'] * 1000:.3f} mm/s", flush=True)
        return row, arrays

    # Separately compile without inspection first; instrumentation is not assumed inert.
    baseline = {spec[0]: rollout(spec) for spec in direct}
    for label, (row, _) in baseline.items():
        old = archive_rows[label]
        print(f"plain {label}: {'PASS' if row['success'] else row['failure']} @ {row['elapsed_s']:.3f} s "
              f"(archive {old['failure']} @ {old['simulated_seconds']:.3f} s)", flush=True)
    episodes = []
    with gzip.open(output / "solved-rows.jsonl.gz", "xt", compresslevel=1) as stream:
        context = install_rows(env, jax, jp, np)
        # Drop the no-probe wrapper's cached executable, not the admitted state.
        plain.clear_cache()
        for spec in variants:
            row, arrays = rollout(spec, context, stream)
            if spec[0] in baseline:
                unprobed, plain_arrays = baseline[spec[0]]
                old = archive_rows[spec[0]]
                row.update(archive=old, unprobed=unprobed,
                    archive_outcome_tick_match=(row["success"], row["failure"], row["ticks"]) ==
                        (old["success"], old["failure"], round(old["simulated_seconds"] / env.dt)),
                    unprobed_arrays_bitwise_equal=all(np.array_equal(v, plain_arrays[k]) for k, v in arrays.items()),
                    archive_metric_delta={k: v - old["episode_metrics"][k] for k, v in row["metrics"].items()})
            episodes.append(row)
    dump_json(output / "report.json", dict(archive=str(archive), archive_evaluation_sha256=sha(archive / "evaluation.json"),
        archive_run_sha256=sha(archive / "run.json"), archive_environment_sha256=sha(archive / "environment.json"),
        checkpoint=str(folder), checkpoint_sha256=manifest["state_sha256"], model_sha256=env.cm.model_sha256,
        source=source, jax=jax.__version__, gpu=jax.devices("gpu")[0].device_kind, case=CASE, world=WORLD,
        rng_shape=[WORLDS, WIDTH], entry=env.curriculum_report, physics_dt=env.dt, decision_dt=env.decision_dt,
        epochs=EPOCHS, release_columns=("source_normal_N", "destination_normal_N", "source_gap_m", "destination_gap_m",
            "source_tread_veto", "destination_tread_veto", "source_slip_mps", "destination_slip_mps",
            "foreign_rf_manifold", "source_closing_mps", "destination_closing_mps", "rf_center_speed_mps"),
        action_coordinates=live["action"]["coordinates"], metric_names=env.metric_names,
        normalizer_count=float(policy.stats.count), latent_std=np.exp(np.clip(policy.params["log_std"], -7., .5)).tolist(),
        training_decisions=0, optimizer_updates=0, stats_adaptation=False, episodes=episodes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-run", type=Path, default=ARCHIVE_RUN)
    parser.add_argument("--name", required=True, help="Fresh direct child of outputs/c-release-case420")
    args = parser.parse_args()
    archive = args.archive_run.resolve(strict=True)
    target = (OUTPUT_ROOT / args.name).resolve()
    if target.parent != OUTPUT_ROOT or archive.is_relative_to(OUTPUT_ROOT) or OUTPUT_ROOT.is_relative_to(archive):
        parser.error("Use a fresh direct child of the local output root, separate from the archive")
    target.mkdir(parents=True, exist_ok=False)
    os.environ.update(JAX_PLATFORMS="cuda,cpu", JAX_DEFAULT_MATMUL_PRECISION="highest",
                      XLA_PYTHON_CLIENT_PREALLOCATE="false", WARP_CACHE_PATH=str(OUTPUT_ROOT / "warp-cache"),
                      JAX_COMPILATION_CACHE_DIR=str(OUTPUT_ROOT / "jax-cache"), CUDA_CACHE_PATH=str(OUTPUT_ROOT / "cuda-cache"))
    replay(archive, target)


if __name__ == "__main__":
    main()
