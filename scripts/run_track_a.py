#!/usr/bin/env python3
"""Serial Track A experiment recipes; every expensive operation uses Research V3."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts import research_v3_campaign as campaign

OLD = ROOT / "outputs/macro2-research-mode-v2"
PLAN = ROOT / "configs/track_a_transfer_campaign_v1.json"


def task(operation="release", limb="LEFT_HAND"):
    source = dict(LEFT_HAND="left_hand", RIGHT_HAND="right_hand", LEFT_FOOT="left_foot", RIGHT_FOOT="right_foot")
    side = "left" if limb == "LEFT_HAND" else "right"
    after = dict(source)
    if operation == "release":
        after.pop(limb)
    else:
        after[limb] = side + "_reach_target"
    return dict(schema="contact_task_v1", id="B_"+operation+"_"+("LH" if side == "left" else "RH")+"_event",
        operation=operation, moving_limb=limb, target_hold=side+"_reach_target", source_contacts=source,
        required_during=[name for name in source if name != limb], desired_after=after,
        desired_force_ratio=0. if operation == "release" else 1., stable_window_s=.5,
        target_tolerance_m=.01, target_landing_required=operation == "transfer", root_region=None,
        context=dict(completion_mode="event", positive_controller="force_feedback_v3"))


def config(operation, *, bank=None, reach=False, limb="LEFT_HAND", **extra):
    modes = dict(validate="gpu_validate", evaluate="gpu_eval", train="gpu_train", native="native_qual", export="pose_opt")
    return dict(operation=operation, mode=modes[operation], phase="contact_physical", contact_impratio=100,
        controller="task_space_reach" if reach else "task_space_target", layout_id="movement_anchor",
        horizon_s=20. if reach else 12., horizon=64, nworld=6, seed=0, updates=0,
        decisions=1000 if reach else 600, bank_job=bank,
        task_list=[task("transfer" if reach else "release", limb)], **extra)


def _same_request(previous, normalized, sources):
    return (previous.get("config") == normalized
        and all(previous.get("sources", {}).get(name) == sha for name, sha in sources.items()))


def reach_baselines(bank, checkpoint_job):
    base = config("evaluate", bank=bank, reach=True, checkpoint_job=checkpoint_job, checkpoint="checkpoint-0000000000")
    return [("reach-baseline-mean", base | dict(policy_sampling="mean")),
        ("reach-baseline-frozen_gaussian-1103", base | dict(policy_sampling="frozen_gaussian", policy_sampling_seed=1103))]


def run(args, supervisor=None):
    if args.phase == "prepare":
        from scripts.prepare_research_v3 import prepare
        plan = json.loads(PLAN.read_text())
        rules = prepare(plan["base_commit"], plan["grant"], plan["verified_capacity"])
        print(json.dumps(dict(authorization=str(campaign.AUTH), preservation_pins=len(rules["old_account_sha256"]))))
        return
    s = supervisor if supervisor is not None else campaign.Supervisor()
    index_path = s.directory / "track-a-index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}

    def job(label, c, cap=3000, delay=0):
        from scripts.track_a_science import implementation_sources
        c = s.validate_config(c)
        if label in index:
            previous = s.get(index[label])
            same = _same_request(previous, c, implementation_sources())
            if previous["state"] == "succeeded" and same:
                return previous
            if same:
                raise RuntimeError("Inspect failed indexed job before a revised recipe: " + label)
            index[label+"-previous-"+previous["id"]] = previous["id"]
        reserved = s.reserve(c, cap)
        index[label] = reserved["id"]
        campaign.monitor.atomic_json(index_path, index)
        result = s.execute(reserved["id"], diagnostic_delay_s=delay)
        if result["state"] != "succeeded":
            raise RuntimeError("Experiment failed: " + label + " " + str(result["details"].get("reason")))
        return result

    if args.phase == "imports":
        for key in ("anchor_bank", "nn32", "nn16", "reach20_init", "lateral_bank", "validation_bank"):
            job(key, dict(operation="import", mode="pose_opt", import_key=key, updates=0, decisions=0, nworld=1), 300,
                delay=30 if key == "anchor_bank" else 0)
    elif args.phase in ("qualify-release", "qualify-reach", "qualify-right"):
        reach = args.phase == "qualify-reach"
        limb = "RIGHT_HAND" if args.phase == "qualify-right" else "LEFT_HAND"
        label = "reach" if reach else "release-RH" if limb == "RIGHT_HAND" else "release"
        bank = index["anchor_bank"]
        for candidate in range(3):
            c = config("native", bank=bank, reach=reach, limb=limb)
            c.update(nworld=1, candidate=candidate, decisions=100 if reach else 60, native_control="positive")
            job(label+"-native-positive-"+str(candidate), c, 900)
        job(label+"-gpu-qualification", config("validate", bank=bank, reach=reach, limb=limb), 3000, delay=30)
    elif args.phase == "release-eval":
        bank = index["release-gpu-qualification"]
        base = config("evaluate", bank=bank)
        base.update(checkpoint_job=index["nn32"], checkpoint="checkpoint-0000000032", prior_job=index["nn16"],
            prior_checkpoint="checkpoint-0000000016", release_random_control=True)
        profiles = [("mean", None, 1.)] + [("frozen_gaussian", seed, 1.) for seed in (1103, 2207, 3301, 4409, 5501)]
        profiles += [("frozen_gaussian", seed, scale) for scale in (.5, 1.5) for seed in (1103, 2207)]
        for mode, seed, scale in profiles:
            c = base | dict(policy_sampling=mode)
            if seed is not None:
                c.update(policy_sampling_seed=seed, policy_sampling_std_scale=scale)
            job("release-eval-"+mode+"-"+str(seed)+"-"+str(scale), c, 3600)
    elif args.phase == "release-native":
        base = config("export", bank=index["release-gpu-qualification"])
        base.update(nworld=1, decisions=0, native_control="closed_loop", checkpoint_job=index["nn32"], checkpoint="checkpoint-0000000032")
        for mode, seed in [("mean", None), *[("frozen_gaussian", seed) for seed in (1103, 2207, 3301)]]:
            c = base | dict(policy_sampling=mode)
            if seed is not None:
                c["policy_sampling_seed"] = seed
            label = "release-export-"+mode+"-"+str(seed)
            exported = job(label, c, 600)
            for candidate in range(3):
                n = c | dict(operation="native", mode="native_qual", decisions=60, candidate=candidate, trace_job=exported["id"])
                job(label+"-native-"+str(candidate), n, 900)
    elif args.phase == "reach-baseline":
        for label, c in reach_baselines(index["reach-gpu-qualification"], index["reach20_init"]):
            job(label, c, 3600)
    elif args.phase == "reach-train":
        c = config("train", bank=index["reach-gpu-qualification"], reach=True)
        c.update(nworld=8, updates=args.updates, checkpoint_job=index["reach20_init"], checkpoint="checkpoint-0000000000", policy_lr=.0002)
        job("reach-train-"+str(args.updates), c, args.cap)
    else:
        raise ValueError(args.phase)
    print(json.dumps(dict(index=index, status={k: v for k, v in s.status().items() if k != "jobs"}), sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True)
    parser.add_argument("--updates", type=int, default=8)
    parser.add_argument("--cap", type=float, default=3600)
    args = parser.parse_args()
    supervisor = campaign.Supervisor() if args.phase != "prepare" else None
    for phase in args.phase.split(","):
        args.phase = phase
        run(args, supervisor)


if __name__ == "__main__":
    main()
