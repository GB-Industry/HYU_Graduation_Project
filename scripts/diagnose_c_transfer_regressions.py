#!/usr/bin/env python3
"""Read-only C goal-control campaign audit and matched Warp replay (no training)."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/c-transfer-verification"
SEED = 42
SEEDS = (3101, 3102, 3103)
WORLD_COUNT = 24
UPDATES = (5, 65, 128)
TRAIN_RUNS = ("rise-scratch", "rise-bc-only", "rise-bcppo", "hand-scratch", "mixed-scratch", "adaptive-scratch")
AUDIT_FILES = ("src/boulder_v1/c_goal_env.py", "src/boulder_v1/c_goal_tasks.py", "src/boulder_v1/unified_gpu.py",
               "src/boulder_v1/gpu_learning.py", "scripts/unified_learning_worker.py")


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def unique_result(campaign, name, filename):
    path, = (campaign / name).rglob(filename)
    return path


def checkpoints(campaign, run, updates):
    picked = Path((campaign / f"{run}-checkpoint.txt").read_text().strip()).resolve(strict=True)
    if not picked.is_relative_to(campaign / run):
        raise ValueError(f"Unexpected checkpoint location: {picked}")
    return [picked.parent / f"checkpoint-{i:010d}" for i in updates]


def audit(campaign, output):
    report = dict(campaign=str(campaign), training={}, evaluation={})
    for name in TRAIN_RUNS:
        path = unique_result(campaign, name, "result.json")
        result = read(path)
        events = [json.loads(line) for line in (path.parent / "events.jsonl").read_text().splitlines()]
        ppo = [e for e in events if e.get("event") == "ppo_update"]
        source = {}
        with zipfile.ZipFile(path.parent / "source.zip") as archive:
            for filename in AUDIT_FILES:
                matches = [x for x in archive.namelist() if x == filename or x.endswith("/" + filename)]
                if len(matches) != 1:
                    raise ValueError(f"Ambiguous archived source: {filename}: {matches}")
                archived = archive.read(matches[0])
                source[filename] = dict(sha256=hashlib.sha256(archived).hexdigest(),
                                        same_as_checkout=archived == (ROOT / filename).read_bytes())
        report["training"][name] = dict(source=source, artifact=str(path), counts=result["counts"],
            last=result["last_training"], teacher_free=result["teacher_free"], bc=result["stance_bc"],
            bc_lineage=result["stance_bc_lineage"], initial_checkpoint=result["initial_checkpoint"],
            final_checkpoint=result["final_checkpoint"], rollouts=[{k: e[k] for k in
                ("cycle", "task_summary", "episode_metrics", "optimizer_metrics") if k in e} for e in ppo])
    for folder in sorted(campaign.iterdir()):
        if folder.name.startswith(("baseline-", "eval-")) and folder.is_dir():
            path = unique_result(campaign, folder.name, "evaluation.json")
            report["evaluation"][folder.name] = dict(artifact=str(path), profiles=[dict(
                **{k: p[k] for k in ("profile", "checkpoint", "summary", "reset_cases", "completed_episode_metrics")},
                latent_std=p.get("latent_std"), trace_examples=p.get("trace_examples")) for p in read(path)])
    write(output / "archive.json", report)


def install_guard_probe(env, jax, jp, np):
    """Observe original applied/endpoint/current solves; never forward-reconstruct contacts."""
    from boulder_v1.support import FORCE_TOLERANCE, MIN_NORMAL_ALIGNMENT

    owner, cm = env.owner, env.cm
    found = defaultdict(dict)
    original = owner._step_impl
    prior_qvel = None

    def step(s, *args):
        nonlocal prior_qvel
        prior_qvel = s.data.qvel
        try:
            return original(s, *args)
        finally:
            prior_qvel = None

    def inspect(phase, d, e):
        p, w, row, valid, sign, match, other = owner._rows(d)
        force = p.efc__force[w[:, None], jp.clip(row[:, None] + jp.arange(4), 0, p.efc__force.shape[1]-1)]
        dim = p.contact__dim
        fn = jp.where(dim == 1, force[:, 0], force.sum(1))
        present = jp.arange(len(w)) < p.nacon.reshape(-1)[0]
        allowed = jp.eye(owner.holds.size, dtype=bool)[env.source]
        outside = (jp.linalg.norm(e.collision_world, axis=-1) > FORCE_TOLERANCE) & ~allowed
        flags = e.loaded_other | outside.any((1, 2))
        _, foot = env._loads(e)
        grip = e.grip_valid & (e.hand_hold == env.source[:2])
        support = (grip[:, 1] & (e.hand_hold[:, 0] == -1) & (e.landing[:, 0] == 0)) if env.hand else grip.all(1)
        support &= foot.all(1)
        if env.hand:
            flags |= e.landing[:, 1] != 0
        bad = flags | ~support

        def capture():
            # Gather only rows of failing worlds: normal-loaded rows, plus free-arm
            # manifold rows which can trip the hand guard without carrying load.
            source = match[:, 2:] & (other[:, 2:] == owner.holds[env.source[2:]])
            geom = p.contact__geom
            arm = (geom[..., None] == env.arm_geom).any((1, 2)) if env.hand else jp.zeros_like(present)
            eligible = bad[w] & ((valid & (fn > 0.)) | (present & arm))
            limit = min(len(w), env.n * 24)
            idx = jp.nonzero(eligible, size=limit, fill_value=0)[0]
            normal = p.contact__frame[idx, None, 0, :] * sign[idx, 2:, None]
            sole = d.geom_xmat[w[idx, None], cm.limb_geoms[2:], :, 2]
            sole_dot = (normal * sole).sum(2)
            tread_dot = (normal * cm.foot_normals[cm.source[2:]]).sum(2)
            point = p.contact__pos[idx, None, :]
            velocity = owner._velocity(d, prior_qvel if phase == "applied" else d.qvel, w[idx, None],
                                       owner.body[owner.eff[2:]], owner.body[other[idx, 2:]], point, point)
            slip = jp.linalg.norm(velocity - (velocity * normal).sum(2, keepdims=True) * normal, axis=-1)
            cone = jp.abs(force[idx, ::2] - force[idx, 1::2]).sum(1) <= fn[idx] + FORCE_TOLERANCE
            gap = p.contact__dist[idx]
            tread = ((jp.minimum(sole_dot, tread_dot) >= MIN_NORMAL_ALIGNMENT) &
                     ((gap <= 0.) & (gap > -cm.rules.max_penetration_m) & (dim[idx] == 3) & cone)[:, None])
            hand_flags = e.landing if env.hand else jp.zeros((env.n, 3))
            if env.hand:
                hand_gap = owner.gap(d, jp.broadcast_to(jp.array([int(cm.source[0]), int(cm.destinations[0])]), (env.n, 2)),
                                     jp.array([0, 0]))
            else:
                hand_gap = jp.zeros((env.n, 2))

            def emit(*args):
                (bad, outside_limb, support, time, loaded_other, foot, grip, hold, hand_flags, hand_gap, nefc,
                 count, idx, world, geom, address, dim, force, fn, point, gap, frame, friction,
                 source, sole_dot, tread_dot, tread, slip, arm, valid) = map(np.asarray, args)
                if int(count) > len(idx):
                    raise RuntimeError("Guard row capture capacity exceeded")
                for i in map(int, np.flatnonzero(bad)):
                    if phase in found[i]:
                        continue
                    rows = []
                    for k in np.flatnonzero(world[:int(count)] == i):
                        width = {1: 1, 3: 4}.get(int(dim[k]), 0)
                        has_force = valid[k] and width > 0 and address[k, -1 if width == 4 else 0] < nefc[i]
                        foot_index = np.flatnonzero(source[k])
                        f = int(foot_index[0]) if foot_index.size else None
                        rows.append(dict(contact_index=int(idx[k]), geom_ids=geom[k].tolist(),
                            pair=[cm.native.geom(int(x)).name for x in geom[k]], point_world_m=point[k].tolist(),
                            separation_m=float(gap[k]), contact_frame_world=frame[k].tolist(), dim=int(dim[k]),
                            efc_address=address[k, :width].tolist(), efc_force=force[k, :width].tolist() if has_force else [],
                            friction=friction[k].tolist(), normal_N=float(fn[k]) if has_force else None,
                            free_arm_manifold=bool(arm[k]), outside_source_pair=f is None and not any(
                                set(geom[k]) == {int(cm.collision_geoms[h]), int(cm.hold_geoms[cm.source[h]])}
                                for h in (0, 1)),
                            source_tread_qualified=bool(tread[k, f]) if f is not None else None,
                            sole_alignment_cos=float(sole_dot[k, f]) if f is not None else None,
                            tread_alignment_cos=float(tread_dot[k, f]) if f is not None else None,
                            tangent_slip_mps=float(slip[k, f]) if f is not None else None))
                    found[i][phase] = dict(interval_end_physics_s=float(time[i]),
                        solve_physics_s=float(time[i]) - (env.dt if phase == "applied" else 0.),
                        outside=bool(outside_limb[i] or loaded_other[i] or (env.hand and hand_flags[i, 1])),
                        loaded_other=bool(loaded_other[i]), support_ok=bool(support[i]), foot_support=foot[i].tolist(),
                        source_grip_valid=grip[i].tolist(), measured_hand_hold=hold[i].tolist(),
                        hand_tread_support_veto=bool(hand_flags[i, 0]) if env.hand else None,
                        hand_outside_veto=bool(hand_flags[i, 1]) if env.hand else None,
                        detached_hand_gap_m=hand_gap[i].tolist() if env.hand else None, rows=rows)

            jax.debug.callback(emit, bad, outside.any((1, 2)), support, d.time, e.loaded_other, foot, grip, e.hand_hold,
                hand_flags, hand_gap, p.nefc, eligible.sum(), idx, w[idx], geom[idx], row[idx, None]+jp.arange(4),
                dim[idx], force[idx], fn[idx], p.contact__pos[idx], gap, p.contact__frame[idx], p.contact__friction[idx],
                source[idx], sole_dot, tread_dot, tread, slip, arm[idx], valid[idx], ordered=True)
            return jp.int32(0)

        jax.lax.cond(bad.any(), capture, lambda: jp.int32(0))

    owner._step_impl = step
    owner._inspect_step = inspect
    env._step_jit = jax.jit(env._step)
    return found


def replay(campaign, output, task):
    import jax
    import jax.numpy as jp
    import numpy as np

    from boulder_v1 import gpu_learning as learning
    from boulder_v1.c_goal_env import CGoalEnv, GRIP, LOAD, PELVIS, RATE, ROTATION, WAYPOINT
    from boulder_v1.c_goal_tasks import build_fixture
    from boulder_v1.contact_curriculum import INTEGRATION_FIELDS

    if jax.default_backend() != "gpu":
        raise RuntimeError("This replay requires the real Warp GPU backend")
    hand = task == "hand"
    layout, family = ("slab_hand", "detached_hand") if hand else ("compact_anchor", "rise")
    cm, fixture = build_fixture(layout, "baseline")
    archive_eval = "eval-hand" if hand else "eval-rise-compact"
    archived_profiles = read(unique_result(campaign, archive_eval, "evaluation.json"))
    mean_rows = archived_profiles[0]["rows"]
    cases = sorted({r["reset_case"] for r in mean_rows})
    # Keep the exact first archived world of each case, and supplement the hand
    # sample with the archived mean's exceptional support failure if needed.
    source_worlds = [next(r["world"] for r in mean_rows if r["reset_case"] == c) for c in cases]
    if hand:
        source_worlds += [r["world"] for r in mean_rows if r["failure"] == 1 and r["world"] not in source_worlds]
    source_rows = [mean_rows[i] for i in source_worlds]
    runs = (("hand-scratch", UPDATES),) if hand else (("rise-scratch", UPDATES), ("rise-bc-only", (0,)), ("rise-bcppo", UPDATES))
    sessions = {f"{run}-{i}": path for run, updates in runs for i, path in zip(updates, checkpoints(campaign, run, updates), strict=True)}
    policies, configs, metadata = {}, {}, {}
    for label, path in sessions.items():
        manifest = read(path / "manifest.json")
        if manifest["contracts"]["model_abi"]["xml_sha256"] != cm.model_sha256:
            raise ValueError(f"Fixture hash does not match checkpoint: {path}")
        policies[label], configs[label], _ = learning.load_checkpoint(path, expected_contracts=manifest["contracts"])
        metadata[label] = dict(path=str(path), sha256=manifest["state_sha256"], config=manifest["config"])
    final = f"{task}-scratch-128"
    configs["initial"] = configs[final]
    policies["initial"] = learning.init_learner(206, seed=SEED, config=configs["initial"])
    # label, actor, seed, zero-mean, optional common std, allowed action coordinates.
    width = 40
    variants = [("feedback", None, None, False, None, ())]
    for label in policies:
        variants.append((label + "/mean", label, None, False, None, tuple(range(width))))
        variants += [(label + f"/gaussian-{seed}", label, seed, False, None, tuple(range(width))) for seed in SEEDS]
    variants += [(f"random-std-{std}/{seed}", "initial", seed, True, std, tuple(range(width)))
                 for std in (.06, .12, .18) for seed in SEEDS]
    final_policies = [final] if hand else [final, "rise-bcppo-128"]
    variants += [(label + f"/random-matched-{seed}", label, seed, True, None, tuple(range(width)))
                 for label in final_policies for seed in SEEDS]
    variants += [(label + f"/gaussian-std-.12-{seed}", label, seed, False, .12, tuple(range(width)))
                 for label in final_policies for seed in SEEDS]
    groups = {"hinges": range(27), "rate": (RATE,), "pelvis": range(PELVIS.start, PELVIS.stop),
              "rotation": range(ROTATION.start, ROTATION.stop), "waypoint": range(WAYPOINT.start, WAYPOINT.stop),
              "grips": range(GRIP.start, GRIP.stop), "load": (LOAD,)}
    for label in final_policies:
        for name in (("hinges", "rate", "waypoint") if hand else ("hinges", "rate", "pelvis", "rotation", "load")):
            variants.append((label + "/zero-" + name, label, None, False, None, tuple(sorted(set(range(width)) - set(groups[name])))))
            variants.append((label + "/only-" + name, label, None, False, None, tuple(groups[name])))

    batch = len(source_worlds)
    env = CGoalEnv(cm, batch * len(variants), fixture=fixture, seed=SEED, family=family, eval_bank="development")
    for label, path in sessions.items():
        archived = read(path / "manifest.json")["contracts"]
        live = json.loads(json.dumps(env.contracts))
        for key in ("action", "observation", "model_abi", "profile"):
            if archived[key] != live[key]:
                raise ValueError(f"ABI mismatch in {label}: {key}")
        for key in set(live["environment"]) - {"curriculum"}:
            if archived["environment"][key] != live["environment"][key]:
                raise ValueError(f"Physical or controller mismatch in {label}: {key}")

    state = env.initial()
    # Duplicate each selected lane's exact integration/owner fields, not just
    # its pose. A single forward populates derived arrays before forced IDs.
    src = jp.tile(jp.asarray(source_worlds), len(variants))
    table = np.asarray(env.table[0]).tolist()
    sample = jp.tile(jp.asarray([table.index(r["reset_case"]) for r in source_rows]), len(variants))

    @jax.jit
    def match(first, src, sample):
        d = first.dynamics
        fields = jax.tree.map(lambda x: x[src], d[1:])
        data = env.owner.forward(d.data.replace(**{k: getattr(d.data, k)[src] for k in INTEGRATION_FIELDS}), fields[0])
        d = type(d)(data, *fields)
        e = env.owner.measure(data, d.active_eq, data.qvel)
        return env._start(d, e, first.goal.key[src], sample, first.reference[src], first.rate[src])

    state = match(state, src, sample)
    if bool(state.operational_abort.any()):
        raise RuntimeError("Matched start forward failed")
    initial_fields = dict(**{k: getattr(state.dynamics.data, k) for k in INTEGRATION_FIELDS},
                          anchors=state.dynamics.anchors, active_eq=state.dynamics.active_eq,
                          stamina=state.dynamics.stamina, violation=state.dynamics.violation_s,
                          cooldown=state.dynamics.cooldown_s, support=state.dynamics.support_s,
                          reference=state.reference, rate=state.rate, raw_obs=state.obs, case=state.goal.case)
    init = jax.device_get(initial_fields)
    for name, values in init.items():
        np.testing.assert_allclose(values.reshape(len(variants), batch, *values.shape[1:]),
            np.broadcast_to(values[:batch], (len(variants), batch, *values.shape[1:])), rtol=0.,
            atol=2e-5 if name == "raw_obs" else 0., err_msg=name)
    np.savez_compressed(output / "initial.npz", **init)

    for label, policy in policies.items():
        metadata.setdefault(label, {}).update(stats_count=float(policy.stats.count),
            normalization="unadapted archived stats; initial uses identity stats",
            latent_std=np.exp(np.clip(np.asarray(policy.params["log_std"]), -7., .5)).tolist())
    np.savez_compressed(output / "normalizers.npz", **{f"{label}.{field}": np.asarray(getattr(policy.stats, field))
        for label, policy in policies.items() for field in ("count", "mean", "m2")})

    @jax.jit
    def action(obs, noise):
        actions, normalized, means, latents = [], [], [], []
        for i, (_, label, seed, random, override, keep) in enumerate(variants):
            raw = obs[i*batch:(i+1)*batch]
            if label is None:
                values = jp.zeros((batch, width))
                norm, mean, latent = raw, values, values
            else:
                policy, cfg = policies[label], configs[label]
                norm = learning.normalize(policy.stats, raw)
                mean, log_std, _ = learning.actor_critic(policy.params, norm, cfg.actor_mean_bound)
                if random:
                    mean = jp.zeros_like(mean)
                std = jp.exp(log_std) if override is None else override
                latent = mean + std * noise[SEEDS.index(seed)] if seed is not None else mean
                mask = jp.zeros(width).at[jp.asarray(keep)].set(1.)
                values = jp.tanh(latent) * mask
            normalized.append(norm)
            means.append(mean)
            latents.append(latent)
            actions.append(values)
        return dict(zip(("action", "normalized_obs", "mean", "latent"), map(jp.concatenate,
                        (actions, normalized, means, latents)), strict=True))

    def frame(s):
        d, g = s.dynamics.data, s.goal
        quality = (1. - jp.linalg.norm(d.site_xpos[:, cm.limb_sites[0]]-g.target, axis=1) / g.value
                   if hand else jp.sum((d.subtree_com[:, env.root_body]-g.com)*g.axis, axis=1)/g.value)
        return dict(qpos=d.qpos, qvel=d.qvel, time=d.time, ticks=s.ticks, anchors=s.dynamics.anchors,
            eq_active=d.eq_active, active_eq=s.dynamics.active_eq, reference=s.reference, rate=s.rate, ctrl=d.ctrl,
            case=g.case, quality=quality, best_quality=g.best, current_dwell_s=jp.maximum(s.stable_ticks-1, 0)*env.dt,
            episode_metrics=s.episode_metrics, reward=s.reward, done=s.done, success=s.success, failure=s.failure,
            operational_abort=s.operational_abort, raw_obs=s.obs, **env.trace_fields(s))

    print(f"{task}: {env.n} lanes admitted; replaying {len(variants)} profiles", flush=True)
    found = install_guard_probe(env, jax, jp, np)
    keys = [jax.random.PRNGKey(seed) for seed in SEEDS]
    frames, actions = [jax.device_get(frame(state))], []
    for i in range(env.horizon_steps):
        key_draw = [jax.random.split(k) for k in keys]
        keys = [p[0] for p in key_draw]
        noise = jp.stack([jax.random.normal(p[1], (WORLD_COUNT, width))[jp.asarray(source_worlds)] for p in key_draw])
        emitted = action(state.obs, noise)
        state = env.step(state, jp.where(state.done[:, None], 0., emitted["action"]))
        actions.append(jax.device_get(emitted))
        frames.append(jax.device_get(frame(state)))
        if frames[-1]["operational_abort"].any():
            raise RuntimeError(f"Operational abort at decision {i+1}")
        if frames[-1]["done"].all():
            break
    jax.effects_barrier()

    arrays = {k: np.stack([f[k] for f in frames]) for k in frames[0]}
    controls = {k: np.stack([f[k] for f in actions]) for k in actions[0]}
    np.savez_compressed(output / "frames.npz", **arrays)
    np.savez_compressed(output / "actions.npz", **controls)
    (output / "model.xml").write_text(cm.xml)
    archived_index = {p["profile"]["label"]: p["rows"] for p in archived_profiles}
    episodes = []
    for i in range(env.n):
        (name, actor, seed, zero_mean, std, _), original = variants[i//batch], source_rows[i % batch]
        end, = np.flatnonzero(arrays["done"][1:, i] & ~arrays["done"][:-1, i]) + 1
        row = {k: arrays[k][end, i].item() for k in ("success", "failure", "ticks", "time", "case", "quality", "best_quality", "current_dwell_s")}
        phase_rows = {k: v for k, v in found.get(i, {}).items()
                      if abs(v["interval_end_physics_s"] - row["time"]) < env.dt/2} if row["failure"] in (1, 2) else {}
        if row["failure"] in (1, 2) and not phase_rows:
            raise RuntimeError(f"Physical guard code {row['failure']} without matching first solve: lane {i}")
        a = controls["action"][:end, i]
        metrics = dict(zip(env.metric_names, arrays["episode_metrics"][end, i].tolist(), strict=True))
        archived = None
        if actor == final:
            profile = "random-3101" if zero_mean and seed == 3101 else name.split("/", 1)[1]
            if profile in archived_index:
                archived = archived_index[profile][original["world"]]
        episodes.append(dict(lane=i, variant=name, seed=seed, source_world=original["world"], std_override=std,
            decision_end=int(end), elapsed_s=row["ticks"]*env.dt,
            peak_observed_quality=float(arrays["quality"][:end+1, i].max()), reward=float(arrays["reward"][1:end+1, i].sum()),
            rms_action_groups={k: float(np.sqrt(np.mean(a[:, list(v)]**2))) for k, v in groups.items()},
            mean_action=a.mean(0).tolist(), obs_clip_fraction=float((np.abs(controls["normalized_obs"][:end, i]) >= 10.).mean()) if actor else None,
            metrics=metrics, first_failed_epochs=phase_rows, archive_comparison=archived, **row))
    write(output / "report.json", dict(task=task, model_sha256=cm.model_sha256, jax=jax.__version__,
        normalizer="checkpoint-specific, frozen; initial identity", seeds=SEEDS, entry_seed=SEED, archive_noise_shape=[WORLD_COUNT, width],
        entry=env.curriculum_report, optimizer_updates=0, physics_dt=env.dt, decision_dt=env.decision_dt,
        controls_index=env.contracts["action"]["coordinates"], checkpoints=metadata, episodes=episodes))
    for variant in dict.fromkeys(r["variant"] for r in episodes):
        rows = [r for r in episodes if r["variant"] == variant]
        print(variant, dict(Counter((r["case"], "pass" if r["success"] else r["failure"]) for r in rows)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--suite", choices=("archive", "rise", "hand"), required=True)
    parser.add_argument("--name", required=True, help="New subdirectory of outputs/c-transfer-verification")
    args = parser.parse_args()
    campaign = args.campaign.resolve(strict=True)
    if not (campaign / "DONE").is_file():
        parser.error("Require a completed historical campaign")
    target = (OUTPUT / args.name).resolve()
    if (target.parent != OUTPUT or campaign.is_relative_to(OUTPUT) or OUTPUT.is_relative_to(campaign)):
        parser.error("Require a new direct child of the local verification directory, outside the campaign")
    os.umask(0o022)
    target.mkdir(parents=True, exist_ok=False)
    if args.suite == "archive":
        audit(campaign, target)
    else:
        # These are set before importing either JAX or Warp.
        for key, setting in dict(JAX_PLATFORMS="cuda,cpu", JAX_DEFAULT_MATMUL_PRECISION="highest",
                XLA_PYTHON_CLIENT_PREALLOCATE="false", WARP_CACHE_PATH=str(OUTPUT / "warp-cache"),
                JAX_COMPILATION_CACHE_DIR=str(OUTPUT / "jax-cache"), CUDA_CACHE_PATH=str(OUTPUT / "cuda-cache")).items():
            os.environ[key] = setting
        replay(campaign, target, args.suite)


if __name__ == "__main__":
    main()
