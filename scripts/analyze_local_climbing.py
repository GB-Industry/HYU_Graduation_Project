#!/usr/bin/env python3
"""Offline artifact analysis. No application imports, inference or device probes.

Prints an interim snapshot to stdout; never writes artifacts or campaign state.
API: analyze_release(job), paired_comparison(left, right), audit_release(row),
wilson(successes, total), root_counters(root). NPZ reads disable pickle.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import NormalDist
import xml.etree.ElementTree as ET
import zipfile

import numpy as np


SEEDS = (1103, 2207, 3301, 4409, 5501)
PHASES = ("prepare", "unloaded", "released", "landed", "stable")
GROUPS = ("upper", "leg", "waist", "total")
FAILURES = {0: "none", 4: "grip_invalid_or_lost", 7: "forbidden_source_recontact", 14: "task_horizon_unqualified"}


def load_json(path):
    return json.loads(Path(path).read_text())


def wilson(successes, total):
    if not total:
        return None
    z = NormalDist().inv_cdf(.975)
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [center - radius, center + radius]


def distribution(values):
    a = np.asarray(values, dtype=float).ravel()
    finite = a[np.isfinite(a)]
    if not finite.size:
        return {"n": 0, "nonfinite": int(a.size)}
    return dict(n=int(finite.size), nonfinite=int(a.size - finite.size),
                min=float(finite.min()), median=float(np.median(finite)),
                mean=float(finite.mean()), max=float(finite.max()))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checkpoint_marginals(checkpoint, expected_sha):
    """Read only the pinned log_std leaf, not weights, hidden activations or means."""
    checkpoint = Path(checkpoint)
    manifest = load_json(checkpoint / "manifest.json")
    if manifest["state_sha256"] != expected_sha or sha(checkpoint / "state.npz") != expected_sha:
        raise ValueError("Checkpoint data hash mismatch")
    if (manifest["schema"] != "boulder_gpu_learner_v1"
            or manifest["arrays"]["leaf_0008"] != dict(shape=[26], dtype="float32")
            or manifest["arrays"]["leaf_0007"] != dict(shape=[128, 128], dtype="float32")
            or manifest["config"]["active_actions"] != 10):
        raise ValueError("Unknown explicit log_std leaf layout")
    with np.load(checkpoint / "state.npz", allow_pickle=False) as archive:
        log_std = archive["leaf_0008"].astype(float)
    if log_std.shape != (26,) or not np.isfinite(log_std).all():
        raise ValueError("Invalid saved log_std")
    sigma = np.exp(np.clip(log_std, -7., .5))
    return dict(checkpoint=str(checkpoint), state_sha256=expected_sha, log_std_leaf="leaf_0008",
        active_log_std=log_std[:10].tolist(), active_sigma=sigma[:10].tolist(),
        active_sigma_distribution=distribution(sigma[:10]),
        support_sigma=float(sigma[7]), grip_sigma=float(sigma[8]),
        max_active_relative_deviation_from_half=float(np.max(np.abs(sigma[:10] / .5 - 1))),
        scale_interpretation="Worker scale multiplies latent std: 0.5/1.5 imply variance multipliers 0.25/2.25, not 0.5/1.5.")


def saved_source_audit(job, run):
    names = ("scripts/local_gpu_worker.py", "src/boulder_v1/gpu_contact_task_env.py",
             "src/boulder_v1/gpu_env.py", "src/boulder_v1/gpu_learning.py", "src/boulder_v1/contact_task.py")
    sources = {}
    with zipfile.ZipFile(Path(job) / "source.zip") as bundle:
        for name in names:
            data = bundle.read(name)
            digest = hashlib.sha256(data).hexdigest()
            if digest != run["source"]["sha256"][name]:
                raise ValueError("Captured source hash mismatch: " + name)
            sources[name] = dict(sha256=digest)
            if name.endswith("local_gpu_worker.py"):
                sources[name]["sampling_lines"] = [line.strip() for line in data.decode().splitlines()
                    if any(s in line for s in ("noise =", "sigma =", "selected_mean =", "action = jp.tanh", "mode == 3"))]
    return dict(verified_archive_members=sources, executed=False)


def collision_equality_model(job):
    root = ET.parse(Path(job) / "model.xml").getroot()
    default = root.find("default/geom")
    defaults = default.attrib if default is not None else {}
    names = ("left_hand_geom", "right_hand_geom", "left_foot_geom", "right_foot_geom",
             "geom_left_hand", "geom_right_hand", "geom_left_foot", "geom_right_foot")
    geoms = {}
    for geom in root.findall(".//worldbody//geom"):
        if geom.get("name") in names:
            geoms[geom.get("name")] = {key: int(geom.get(key, defaults.get(key, "1")))
                                      for key in ("contype", "conaffinity")}
    equalities = [dict(type=e.tag, **e.attrib) for e in root.findall("equality/*")]
    return dict(model_sha256=sha(Path(job) / "model.xml"), physical_geom_masks=geoms,
                explicit_contact_pairs=len(root.findall("contact/pair")),
                excluded_body_pairs=len(root.findall("contact/exclude")), equalities=equalities,
                foot_equalities=[e for e in equalities if "foot" in json.dumps(e)],
                scope="Saved XML, not a compiled physics query. Cosmetic noncolliders and adjacent-body exclusions remain; dynamic equality evidence only in saved traces.")


def trace_summary(path, rows, contracts, equalities):
    """Summarize saved samples; never reconstruct a policy on any observation."""
    layout = contracts["observation"]["layout"]
    with np.load(path, allow_pickle=False) as archive:
        required = ("obs", "action", "done", "ticks", "eq_active", "metric_phase")
        missing = [k for k in required if k not in archive.files]
        if missing:
            return dict(available=False, missing=missing)
        obs, action, done, ticks, eq, phase = (archive[k] for k in required)
        support = {k: archive["metric_" + k] for k in ("applied_support_valid", "endpoint_support_valid")}
    if obs.shape[:2] != done.shape or action.shape[:2] != done.shape or ticks.shape != done.shape:
        raise ValueError("Misaligned saved trace")
    # The worker repeats held actions at 50 Hz, and appends a zero-action terminal
    # snapshot. Count only actual 5 Hz decisions before done when describing actions.
    active = ~done
    active[-1] = False
    decisions = active & (np.arange(len(done))[:, None] % 10 == 0)
    observed = np.concatenate((np.ones((1, done.shape[1]), bool), np.diff(ticks, axis=0) > 0))
    commands = obs[..., slice(*layout["commands"])]
    per_phase = {}
    for code, name in enumerate(PHASES):
        mask = decisions & (phase == code)
        cmask = active & (phase == code)
        channels = {}
        for channel, cname in ((7, "support"), (8, "grip")):
            values = action[..., channel][mask]
            channels[cname] = dict(action=distribution(values),
                command_50hz=distribution(commands[..., channel][cmask]),
                negative_release_decision_fraction=float(np.mean(values < -.5)) if values.size else None,
                positive_capture_intent_fraction=float(np.mean(values > .5)) if values.size else None)
            if Path(path).name == "mean-traces.npz":
                channels[cname]["latent_mean_from_atanh_saved_action"] = distribution(np.arctanh(values.astype(float)))
            if channel == 7:
                channels[cname]["absolute_support_target"] = distribution((1 - values.astype(float)) / 2)
        per_phase[name] = dict(decisions=int(mask.sum()), active_50hz_samples=int(cmask.sum()), channels=channels)
    release_mask = np.zeros(done.shape, bool)
    successful_worlds = []
    eq_outcomes = []
    for row in rows:
        w = row["world"]
        final = int(ticks[:, w].max())
        index = int(np.argmax(ticks[:, w]))
        moving = row["moving"]
        selected = [i for i, e in enumerate(equalities) if e.get("site1") == ("left_hand_site" if moving == 0 else "right_hand_site")]
        other = [i for i, e in enumerate(equalities) if e.get("site1") == ("right_hand_site" if moving == 0 else "left_hand_site")]
        if row["task_success"]:
            successful_worlds.append(w)
            release_mask[:, w] = (ticks[:, w] >= final - round(row["task_window_s"] / .002)) & observed[:, w]
        eq_outcomes.append(dict(world=w, start_id=row["start_id"], initial_active=np.flatnonzero(eq[0, w]).tolist(),
            terminal_active=np.flatnonzero(eq[index, w]).tolist(),
            selected_hand_terminal_off=bool(not np.any(eq[index, w, selected])),
            other_hand_terminal_count=int(np.sum(eq[index, w, other]))))
    slip = obs[..., slice(*layout["foot_slip"])]
    force = obs[..., slice(*layout["foot_force"])] * 800.
    hand_active = obs[..., slice(*layout["hand_active"])]
    hand_rows = obs[..., slice(*layout["hand_rows"])] * 3.
    release = dict(successful_worlds=successful_worlds, sampled_states=int(release_mask.sum()),
        endpoint_slip_m_s=distribution(slip[release_mask]),
        sampled_applied_support_all_valid=bool(np.all(support["applied_support_valid"][release_mask])) if release_mask.any() else None,
        sampled_endpoint_support_all_valid=bool(np.all(support["endpoint_support_valid"][release_mask])) if release_mask.any() else None,
        left_hand_active=distribution(hand_active[..., 0][release_mask]),
        right_hand_active=distribution(hand_active[..., 1][release_mask]),
        left_hand_equality_rows=distribution(hand_rows[..., 0][release_mask]),
        right_hand_equality_rows=distribution(hand_rows[..., 1][release_mask]))
    for foot in range(2):
        vals = []
        for row in rows:
            w = row["world"]
            vals.extend(force[:, w, foot * 8 + row["source"][foot + 2]][release_mask[:, w]].tolist())
        release[("left" if foot == 0 else "right") + "_source_foot_normal_N"] = distribution(vals)
    if release_mask.any():
        selected_eq = [i for i, e in enumerate(equalities) if e.get("site1") == "left_hand_site"]
        release["all_selected_hand_equalities_off"] = bool(not np.any(eq[..., selected_eq][release_mask]))
    return dict(available=True, path=str(path), decision_count=int(decisions.sum()),
        recorded_arrays=dict(obs=list(obs.shape), action=list(action.shape), eq_active=list(eq.shape)),
        phases=per_phase, equality_by_world=eq_outcomes, measured_success_window_samples=release,
        saved_stochastic_state_means_available=False,
        scope="Only stored trajectories. Phase is state before each action/command sample; terminal/frozen action samples excluded. Means inferred from deterministic trace actions only, not stochastic visited states. Traces are 20 ms, guards ran at 2 ms.")


def audit_release(row):
    """Fail closed on absent/invalid measured row evidence; not a new simulation."""
    failed = []

    def require(name, condition):
        if not condition:
            failed.append(name)

    def number(name):
        value = row.get(name)
        return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else math.nan

    task = row.get("task", {})
    limb = task.get("moving_limb")
    moving = ("LEFT_HAND", "RIGHT_HAND", "LEFT_FOOT", "RIGHT_FOOT").index(limb) if limb in (
        "LEFT_HAND", "RIGHT_HAND", "LEFT_FOOT", "RIGHT_FOOT") else -1
    require("release_task", task.get("operation") == "release" and moving >= 0)
    for name in ("physical_valid", "done", "success", "task_success", "task_qualified",
                 "applied_support_valid", "endpoint_support_valid", "force_baseline_available",
                 "source_separated", "target_reference_feasible", "applied_target_reference_feasible",
                 "endpoint_target_reference_feasible", "applied_root_region_inside", "endpoint_root_region_inside"):
        require(name, row.get(name) is True)
    require("failure", row.get("failure") == 0)
    require("operational_abort", row.get("operational_abort") is False)
    require("moving", moving >= 0 and row.get("moving") == moving)
    require("duration", number("duration_s") > 0)
    require("support_full_episode", number("valid_support_s") >= number("duration_s") - 1e-5)
    require("support_fraction", number("valid_support_fraction") >= 1 - 1e-5)
    window = task.get("stable_window_s", math.nan)
    require("declared_window", isinstance(window, (int, float)) and math.isfinite(window) and window >= .5)
    if not isinstance(window, (int, float)):
        window = math.nan
    for name in ("task_window_s", "separation_window_s", "readiness_s"):
        require(name, number(name) >= window - 1e-6)
    require("task_tick_window", number("task_ticks") >= 251)
    require("separation_sample_window", number("separation_samples") >= 251)
    require("task_clock_consistent", abs(number("task_window_s") - max(number("task_ticks") - 1, 0) * .002) <= 1e-6)
    require("separation_clock_consistent", abs(number("separation_window_s") - max(number("separation_samples") - 1, 0) * .002) <= 1e-6)
    if moving >= 0:
        for name in ("applied_source_gap_m", "endpoint_source_gap_m"):
            values = row.get(name, [])
            require(name, len(values) == 4 and values[moving] is not None and values[moving] > .0002)
        for name in ("applied_assembled_contacts", "endpoint_assembled_contacts"):
            values = row.get(name, [])
            require(name, len(values) == 4 and values[moving] == 0)
        for name in ("applied_forces_N", "endpoint_forces_N"):
            values = np.asarray(row.get(name, []), dtype=float)
            require(name, values.shape == (4, 3) and np.isfinite(values).all()
                    and np.linalg.norm(values[moving]) <= 1.)
        ratios = row.get("force_ratios", [])
        desired = task.get("desired_force_ratio", math.nan)
        require("selected_force_ratio", len(ratios) == 4 and ratios[moving] is not None
                and math.isfinite(ratios[moving]) and ratios[moving] <= desired)
        active, holds, source = (row.get(k, []) for k in ("active_contacts", "current_hold_ids", "source"))
        require("selected_inactive", len(active) == 4 and active[moving] is False)
        require("selected_no_hold", len(holds) == 4 and holds[moving] == -1)
        require("required_contacts", len(active) == len(holds) == len(source) == 4
                and all(active[i] is True and holds[i] == source[i] for i in range(4) if i != moving))
        mask = row.get("required_mask", [])
        require("required_mask", len(mask) == 4 and mask == [i != moving for i in range(4)])
        for name in ("applied_sole_normal_load_N", "endpoint_sole_normal_load_N"):
            values = np.asarray(row.get(name, []), dtype=float)
            require(name, values.shape == (2,) and np.isfinite(values).all() and np.all(values > 5.))
        slip = np.asarray(row.get("phase_slip_integral_m", []), dtype=float)
        require("finite_nonnegative_slip_integral", slip.shape == (5, 2) and np.isfinite(slip).all() and np.all(slip >= 0))
        require("slip_integral_consistency", slip.shape == (5, 2) and np.all(slip.sum(axis=0) <= .01 * number("duration_s") + 1e-6))
    return {"strict_success": not failed, "failed_checks": failed}


def episode_key(item):
    row = item["row"]
    return (item["seed"], row["world"], row["start_id"], row["start_index"], row["episode"], row["task_id"])


def paired_comparison(left, right):
    if not left or not right:
        raise ValueError("Pairing requires nonempty episodes")
    a, b = {episode_key(x): x for x in left}, {episode_key(x): x for x in right}
    if len(a) != len(left) or len(b) != len(right) or a.keys() != b.keys():
        raise ValueError("Pairing requires unique, identical seed/world/start/episode/task keys")
    table = Counter()
    clusters = defaultdict(list)
    mismatches = []
    for key, item in a.items():
        other = b[key]
        for field in ("initial_state_sha256", "checkpoint_sha256"):
            if not item[field] or item[field] != other[field]:
                raise ValueError("Unmatched frozen identity: " + field)
        x, y = bool(item["strict_success"]), bool(other["strict_success"])
        table[(x, y)] += 1
        clusters[key[0]].append(int(x) - int(y))
        if x != y:
            mismatches.append(dict(seed=key[0], world=key[1], start_id=key[2], left=x, right=y))
    wins, losses = table[(True, False)], table[(False, True)]
    discordant = wins + losses
    p = min(1., 2 * sum(math.comb(discordant, i) for i in range(min(wins, losses) + 1)) / 2 ** discordant)
    means = [sum(v) / len(v) for v in clusters.values()]
    sizes = [len(v) for v in clusters.values()]
    if len(set(sizes)) != 1:
        raise ValueError("Seed cluster bootstrap currently requires equal cluster sizes")
    # Five seeds have only 5**5 resamples, so enumerate instead of Monte Carlo.
    boot = [sum(v) / len(v) for v in itertools.product(means, repeat=len(means))] if len(means) <= 5 else []
    return dict(n=len(a), both_success=table[(True, True)], both_fail=table[(False, False)],
                left_only=wins, right_only=losses, success_difference=(wins - losses) / len(a) if a else None,
                mcnemar_exact_two_sided_p=p, seed_differences={str(k): sum(v) / len(v) for k, v in clusters.items()},
                seed_cluster_bootstrap_percentile_95=np.quantile(boot, [.025, .975]).tolist() if boot else None,
                bootstrap_resamples=len(boot), discordant_pairs=mismatches,
                inference_caution="Descriptive only: repeated three starts, at most five seed clusters; episode independence is not established.")


def aggregate(items):
    rows = [x["row"] for x in items]
    successes = sum(x["strict_success"] for x in items)
    result = dict(n=len(rows), strict_successes=successes,
                  reported_task_successes=sum(r.get("task_success") is True for r in rows),
                  physical_valid=sum(r.get("physical_valid") is True for r in rows),
                  wilson_95_descriptive=wilson(successes, len(rows)),
                  failure_codes=dict(Counter(str(r.get("failure")) for r in rows)),
                  reported_physical_valid_rejected=[dict(seed=x["seed"], world=x["row"]["world"])
                      for x in items if x["row"].get("physical_valid") is True and not (
                          x["row"].get("failure") in (0, 14) and x["row"].get("operational_abort") is False
                          and isinstance(x["row"].get("duration_s"), (int, float))
                          and isinstance(x["row"].get("valid_support_s"), (int, float))
                          and x["row"]["duration_s"] > 0
                          and x["row"]["valid_support_s"] >= x["row"]["duration_s"] - 1e-5
                          and x["row"].get("applied_support_valid") is True
                          and x["row"].get("endpoint_support_valid") is True)],
                  reported_success_rejected=[dict(seed=x["seed"], world=x["row"]["world"],
                      failed_checks=x["failed_checks"]) for x in items
                      if x["row"].get("task_success") is True and not x["strict_success"]])
    for group, key in (("by_seed", lambda x: str(x["seed"])), ("by_start", lambda x: x["row"]["start_id"])):
        groups = defaultdict(list)
        for item in items:
            groups[key(item)].append(item)
        result[group] = {name: dict(n=len(v), successes=sum(x["strict_success"] for x in v),
            failures=[dict(seed=x["seed"], world=x["row"]["world"], start_id=x["row"]["start_id"],
                failure=x["row"].get("failure"), physical_valid=x["row"].get("physical_valid"),
                failure_name=FAILURES.get(x["row"].get("failure"), "unmapped"),
                task_window_s=x["row"].get("task_window_s"), failed_checks=x["failed_checks"])
                for x in v if not x["strict_success"]]) for name, v in groups.items()}
    result["metrics"] = {name: distribution([r.get(name, math.nan) for r in rows]) for name in (
        "actual_duration_s", "work_J", "valid_support_fraction", "task_window_s", "separation_window_s")}
    result["metrics"]["jerk_squared_integral_rad2_s5"] = distribution([
        sum(r["phase_jerk_squared_rad2_s5"]) for r in rows])
    for i, foot in enumerate(("left", "right")):
        result["metrics"][foot + "_slip_integral_m"] = distribution([
            float(np.asarray(r["phase_slip_integral_m"])[:, i].sum()) for r in rows])
    for i, group in enumerate(GROUPS):
        result["metrics"][group + "_torque_squared_Nm2_s"] = distribution([
            float(np.asarray(r["phase_group_torque_squared_Nm2_s"])[:, i].sum()) for r in rows])
        result["metrics"][group + "_aggregate_rms_torque_Nm"] = distribution([
            float(np.sqrt(np.asarray(r["phase_group_torque_squared_Nm2_s"])[:, i].sum() / r["duration_s"])) for r in rows])
        result["metrics"][group + "_peak_torque_Nm"] = distribution([
            float(np.asarray(r["phase_peak_torque_Nm"])[:, i].max()) for r in rows])
    result["phase_metrics"] = {}
    for phase, name in enumerate(PHASES):
        result["phase_metrics"][name] = {
            field: distribution([r[field][phase] for r in rows]) for field in (
                "phase_duration_s", "phase_work_J", "phase_jerk_squared_rad2_s5")}
        for i, group in enumerate(GROUPS):
            result["phase_metrics"][name][group + "_torque_squared_Nm2_s"] = distribution([
                r["phase_group_torque_squared_Nm2_s"][phase][i] for r in rows])
        for i, foot in enumerate(("left", "right")):
            result["phase_metrics"][name][foot + "_slip_integral_m"] = distribution([
                r["phase_slip_integral_m"][phase][i] for r in rows])
    result["metric_scope"] = "All episodes including failures and horizon timeouts, not video selections. Upper/leg/waist groups are sums across motors. Work is absolute mechanical joint work, not metabolic energy. Integrals are duration-confounded; slip integrals do not establish instantaneous maxima."
    return result


def root_counters(root):
    """Recorded local-root counters only; never repair ledgers or assume crash=0."""
    path = Path(root) / "runs.jsonl"
    events, malformed = [], []
    if path.exists():
        for n, line in enumerate(path.read_text().splitlines(), 1):
            try:
                event = json.loads(line)
                if not isinstance(event, dict):
                    raise ValueError("Not an event object")
                events.append(event)
            except (ValueError, TypeError):
                malformed.append(n)
    starts = {(e.get("run"), e.get("attempt", 0)) for e in events if e.get("event") == "start"}
    ends = {(e.get("run"), e.get("attempt", 0)) for e in events if e.get("event") == "end"}
    runs, totals = [], Counter()
    run_ids = {e.get("run") for e in events if e.get("run")}
    run_ids.update(p.parent.name for p in Path(root).glob("*/run.json"))
    for run in sorted(run_ids):
        directory = Path(root) / run
        result = load_json(directory / "result.json") if (directory / "result.json").exists() else None
        progress = load_json(directory / "progress.json") if (directory / "progress.json").exists() else None
        counts = (result or {}).get("counts")
        if counts is None:
            counts = (progress or {}).get("counts")
        receipt = load_json(directory / "receipt.json") if (directory / "receipt.json").exists() else {}
        known = counts is not None
        if known:
            totals.update(counts)
        runs.append(dict(run=run, status=receipt.get("status", "unreceipted"), counts=counts,
                         counter_source="result.json" if (result or {}).get("counts") is not None else "progress.json" if known else None,
                         counter_coverage="completed_worker" if result and result.get("complete") else
                             "last_recorded_lower_bound" if known else "unknown_not_zero"))
    return dict(root=str(root), snapshot_only=True, runs=runs, recorded_counter_sums=dict(totals),
                unknown_counter_runs=[r["run"] for r in runs if r["counts"] is None],
                unfinished_or_unreconciled_attempts=[list(v) for v in sorted(starts - ends)],
                malformed_ledger_lines=malformed,
                charged_active_s=sum(e.get("active_s", 0) for e in events if e.get("event") == "end"),
                scope="Only this root/runs.jsonl; inherited learner counters are not fresh work.")


def analyze_release(job, *, traces=True):
    job = Path(job)
    run = load_json(job / "run.json")
    result = load_json(job / "result.json")
    task = run["config"].get("task", {})
    if task.get("operation") != "release" or task.get("moving_limb") != "LEFT_HAND":
        raise ValueError("This analysis implements the saved local LEFT_HAND release experiment only")
    if result.get("complete") is not True or any(result.get("fresh_learner_counter_deltas", {}).values()):
        raise ValueError("Require a completed evaluation with no fresh learner updates")
    groups = defaultdict(list)
    profiles, reports = {}, {}
    for profile in run["config"]["profiles"]:
        label = profile["label"]
        if label in reports:
            raise ValueError("Duplicate profile: " + label)
        report = load_json(job / (label + ".json"))
        if not report.get("complete") or report.get("optimizer_updates") != 0 or report.get("stats_adaptation") is not False:
            raise ValueError("Not a completed frozen profile: " + label)
        if report["profile"] != profile:
            raise ValueError("Profile mismatch: " + label)
        if (len(report["rows"]) != run["config"]["nworld"]
                or {row["world"] for row in report["rows"]} != set(range(run["config"]["nworld"]))):
            raise ValueError("Missing or duplicate evaluation worlds: " + label)
        group = label.rsplit("-", 1)[0] if "seed" in profile else label
        reports[label] = report
        profile_items = []
        for row in report["rows"]:
            audit = audit_release(row)
            item = dict(row=row, seed=profile.get("seed"), profile=label, **audit,
                initial_state_sha256=report["initial_state_sha256"],
                checkpoint_sha256=report["checkpoint"]["state_sha256"])
            groups[group].append(item)
            profile_items.append(item)
        profiles[label] = aggregate(profile_items)
    comparisons = {}
    if "gaussian-1.0" in groups and "random-1.0" in groups:
        comparisons["gaussian_1_vs_matched_random"] = paired_comparison(groups["gaussian-1.0"], groups["random-1.0"])
        baseline = [x for x in groups["gaussian-1.0"] if x["seed"] in SEEDS[:3]]
        for name in ("gaussian-0.5", "gaussian-1.5", "grip-only", "mean-grip"):
            if name in groups:
                comparisons["gaussian_1_first_three_seeds_vs_" + name] = paired_comparison(baseline, groups[name])
    identities = {x["checkpoint_sha256"] for v in groups.values() for x in v}
    if len(identities) != 1:
        raise ValueError("Expected one frozen checkpoint")
    model = collision_equality_model(job)
    saved_traces = {}
    if traces:
        for label, report in reports.items():
            path = job / (label + "-traces.npz")
            if path.exists():
                saved_traces[label] = trace_summary(path, report["rows"], result["contracts"], model["equalities"])
    all_items = [x for v in groups.values() for x in v]
    successful_rows = [x["row"] for x in all_items if x["strict_success"]]
    integrity = dict(saved_source=saved_source_audit(job, run), model=model,
        profiles=len(profiles), rows=len(all_items),
        all_initial_state_hashes=sorted({x["initial_state_sha256"] for x in all_items}),
        reported_success_rejections=[dict(profile=x["profile"], world=x["row"]["world"], checks=x["failed_checks"])
            for x in all_items if x["row"].get("task_success") is True and not x["strict_success"]],
        full_episode_support_evidence="Row valid_support_s/duration_s and endpoint/applied flags; captured implementation includes finite forces, equality rows, slip <=0.01 m/s, required contact validity, unexpected contact and overflow guards at 2 ms.",
        instantaneous_row_slip_max_available=False,
        qualification_limit="Row contact fields are terminal evidence plus full-episode counters. Only five profiles have 20 ms traces, not complete 2 ms raw contact streams. Static XML is not dynamic collision certification.")
    integrity["successful_row_measurements"] = {key: distribution([r[key] for r in successful_rows])
        for key in ("task_window_s", "separation_window_s", "readiness_s", "valid_support_fraction")}
    for key in ("applied_source_gap_m", "endpoint_source_gap_m", "force_ratios"):
        integrity["successful_row_measurements"]["selected_" + key] = distribution([r[key][0] for r in successful_rows])
    integrity["reported_physical_valid_rejections"] = [dict(profile=label, **item)
        for label, profile in profiles.items() for item in profile["reported_physical_valid_rejected"]]
    if traces and all(label in saved_traces for label in ("mean", "gaussian-1.0-1103", "random-1.0-1103")):
        initial_actions = {}
        for label in ("mean", "gaussian-1.0-1103", "random-1.0-1103"):
            with np.load(job / (label + "-traces.npz"), allow_pickle=False) as archive:
                initial_actions[label] = archive["action"][0, :, :10].astype(float)
        latent_delta = np.arctanh(initial_actions["gaussian-1.0-1103"]) - np.arctanh(initial_actions["random-1.0-1103"])
        integrity["initial_common_noise_check"] = dict(
            max_latent_delta_minus_saved_mean_error=float(np.max(np.abs(latent_delta - np.arctanh(initial_actions["mean"])))),
            support_initial_latent_means=latent_delta[:, 7].tolist(), grip_initial_latent_means=latent_delta[:, 8].tolist(),
            scope="Inversion of saved tanh actions on shared initial observations, not a policy forward pass.")
    return dict(schema="local_climbing_release_interim_v1", final_campaign_report=False,
        job=str(job), job_complete=result.get("complete"), job_counts=result.get("counts"),
        fresh_learner_counter_deltas=result.get("fresh_learner_counter_deltas"),
        groups={k: aggregate(v) for k, v in groups.items()}, profiles=profiles, comparisons=comparisons,
        integrity=integrity, traces=saved_traces,
        checkpoint_marginals=checkpoint_marginals(result["initial_checkpoint"]["path"], next(iter(identities))),
        limitation="Offline saved evidence only; not Native/GPU conformance, capture, transfer, or deterministic teaching qualification.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--root-counters", action="store_true")
    parser.add_argument("--brief", action="store_true")
    parser.add_argument("--no-traces", action="store_true")
    parser.add_argument("--section", choices=("failures", "effort", "traces", "marginals", "integrity", "counters"))
    args = parser.parse_args(argv)
    report = analyze_release(args.job, traces=not args.no_traces)
    if args.root_counters or args.section == "counters":
        report["root_counters"] = root_counters(args.job.parent)
    if args.brief and not args.section:
        report["groups"] = {k: {name: v[name] for name in (
            "n", "strict_successes", "reported_task_successes", "physical_valid", "wilson_95_descriptive",
            "failure_codes", "reported_success_rejected")} for k, v in report["groups"].items()}
        for key in ("profiles", "traces", "integrity", "checkpoint_marginals"):
            report.pop(key)
        for v in report["comparisons"].values():
            v.pop("discordant_pairs")
    if args.section == "failures":
        report = {k: {name: v[name] for name in ("by_seed", "by_start")} for k, v in report["groups"].items()}
    elif args.section == "effort":
        report = {kind: {k: v["metrics"] for k, v in report[kind].items()} for kind in ("groups", "profiles")}
    elif args.section:
        report = report[{"traces": "traces", "marginals": "checkpoint_marginals", "integrity": "integrity", "counters": "root_counters"}[args.section]]
    if args.brief and args.section == "effort":
        report = {k: {name: [stats["min"], stats["max"]] for name, stats in v.items() if name in (
            "actual_duration_s", "work_J", "upper_torque_squared_Nm2_s", "leg_torque_squared_Nm2_s",
            "jerk_squared_integral_rad2_s5", "left_slip_integral_m", "right_slip_integral_m")}
            for k, v in report["groups"].items()}
    if args.brief and args.section == "failures":
        report = {k: dict(
            seed_successes={seed: [s["successes"], s["n"]] for seed, s in v["by_seed"].items()},
            start_successes={start: [s["successes"], s["n"]] for start, s in v["by_start"].items()},
            failures=[[f["seed"], f["world"], f["start_id"], f["failure"]]
                for s in v["by_seed"].values() for f in s["failures"]]) for k, v in report.items()}
    if args.brief and args.section == "traces":
        report = {k: dict(decision_count=v["decision_count"],
            phases={name: dict(decisions=p["decisions"], channels={channel: {
                field: stats for field, stats in c.items() if field in (
                    "action", "command_50hz", "negative_release_decision_fraction", "latent_mean_from_atanh_saved_action")}
                for channel, c in p["channels"].items()}) for name, p in v["phases"].items() if p["decisions"]},
            measured_success_window_samples=v["measured_success_window_samples"])
            for k, v in report.items()}
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
