#!/usr/bin/env python3
"""Read-only historical byte/provenance audit, NOT fresh native verification.

Only the explicit CLI report is written, exclusively under this worktree's
outputs/. No application imports, NPZ loading, video decoding or native execution.
Git objects at the pinned base, never current worktree sources, bind the controller.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BASE_COMMIT = "b20be17585041e6558db4be42f48ad0c7bb8a925"
DEFAULT_ARTIFACT_ROOT = Path(
    "/home/yuchan/Desktop/project/boulder_prototype-functional-climbing/outputs/natural-climbing-v1"
)
ROUTE = [["LEFT_FOOT", "foot_target"], ["RIGHT_HAND", "reach_target"],
         ["RIGHT_FOOT", "right_foot_target"], ["LEFT_HAND", "left_reach_target"]]
NATIVE = ("2ms", "1ms", "negative")
VIEWS = ("rear", "side", "front")
ROLES = {"authorization", "journal", "milestone", "regression", "regression_manifest"}
ROLES |= {f"{name}.{kind}" for name in NATIVE for kind in ("request", "result", "record", "xml", "npz")}
ROLES |= {f"{name}.{kind}" for name in VIEWS for kind in ("request", "result", "report", "video")}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _payload(value):
    return _sha(json.dumps({k: v for k, v in value.items() if k != "payload_sha256"},
                           sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _json(data):
    value = json.loads(data, object_pairs_hook=_pairs)
    _require(type(value) is dict, "Expected JSON object")
    # Also rejects nonfinite numbers in nested arrays/objects.
    json.dumps(value, allow_nan=False)
    return value


def _number(value):
    _require(type(value) in (int, float) and math.isfinite(value), "Expected finite number")
    return value


def _near(a, b):
    return math.isclose(_number(a), _number(b), rel_tol=0., abs_tol=1e-8)


def _git(repo, *args):
    return subprocess.run(["git", "--no-replace-objects", "-C", str(repo), *args],
                          check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          env={**os.environ, "GIT_OPTIONAL_LOCKS": "0", "GIT_NO_LAZY_FETCH": "1"}, timeout=30).stdout


def verify_baseline(artifact_root=DEFAULT_ARTIFACT_ROOT, *, config=None, repo_root=ROOT):
    """Return an audit report only after every pin/link/archived claim passes.

    A supplied config supports small synthetic unit fixtures; the CLI always uses
    the checked-in pins. Absolute historical paths are identities, never read paths.
    """
    try:
        if config is None:
            config = _json((ROOT / "configs/macro2_baseline.json").read_bytes())
        _require(config["format_version"] == "macro2_baseline_pins_v1"
                 and config["base_commit"] == BASE_COMMIT, "Wrong config schema/base pin")
        _require(set(config["positives"]) == {"2ms", "1ms"}, "Positive roles changed")
        root = Path(artifact_root).resolve(strict=True)
        historical = Path(config["artifact_root"])
        _require(historical.is_absolute(), "Historical artifact root must be absolute")
        pins, documents, files = {}, {}, {}
        for pin in config["artifacts"]:
            role, relative, digest = pin["role"], Path(pin["path"]), pin["sha256"]
            _require(role in ROLES and role not in pins, "Unknown/duplicate artifact role")
            _require(not relative.is_absolute() and ".." not in relative.parts
                     and relative.parts, "Unsafe artifact path")
            _require(re.fullmatch(r"[0-9a-f]{64}", digest) is not None, "Invalid SHA256 pin")
            path = (root / relative).resolve(strict=True)
            _require(path.is_relative_to(root) and path.is_file(), "Artifact escapes root/not a file")
            _require(path not in files.values(), "Duplicate artifact path")
            with path.open("rb") as stream:
                data = stream.read() if relative.suffix == ".json" else None
                actual = _sha(data) if data is not None else hashlib.file_digest(stream, "sha256").hexdigest()
            _require(actual == digest, f"Artifact SHA256 mismatch: {pin['path']}")
            pins[role], files[role] = pin, path
            if relative.suffix == ".json":
                value = _json(data)
                if role in {"journal", "milestone"} or role.endswith((".request", ".result", ".record")):
                    _require(value["payload_sha256"] == _payload(value), f"Payload SHA256 mismatch: {role}")
                documents[role] = value
        _require(set(pins) == ROLES, "Missing artifact roles")
        journal, milestone = documents["journal"], documents["milestone"]
        _require(journal["native_dispatches"] == milestone["native_dispatches"] == 10
                 and milestone["active_attempts"] == 0 and milestone["guard_violations"] == [],
                 "Milestone/journal closeout changed")
        _require(milestone["prior_ledger_unchanged_sha256"] == documents["authorization"]["prior_macro_ledger_sha256"],
                 "Prior-ledger digest reference changed")
        _require(all(a["state"] in {"finished", "failed_or_incomplete"} for a in journal["attempts"]), "Active journal attempt")
        for name in NATIVE + VIEWS:
            request, result = documents[f"{name}.request"], documents[f"{name}.result"]
            output = historical / Path(pins[f"{name}.request"]["path"]).parent
            _require(request["output"] == str(output), f"Request output identity: {name}")
            _require(request["authorization_sha256"] == pins["authorization"]["sha256"], "Authority link")
            _require(request["kind"] == ("native" if name in NATIVE else "render"), "Request kind")
            matches = [a for a in journal["attempts"] if a["output"] == str(output)]
            _require(len(matches) == 1, f"Missing/ambiguous journal link: {name}")
            entry = matches[0]
            for field, expected in (("request_sha256", pins[f"{name}.request"]["sha256"]),
                                    ("result_sha256", pins[f"{name}.result"]["sha256"]),
                                    ("producer_git", request["producer_git"]), ("kind", request["kind"]),
                                    ("state", "finished"),
                                    ("started_utc", request["started_utc"]), ("complete", True),
                                    ("physical_success", result["physical_success"]),
                                    ("native_steps", result["native_steps"])):
                _require(type(entry[field]) is type(expected) and entry[field] == expected,
                         f"Journal {field} link: {name}")
            _require(result["complete"] is True and result["sources_unchanged"] is True
                     and result["visual_naturalness_verified"] is False, "Incomplete/overclaimed receipt")
        sources = []
        for name in ("2ms", "1ms"):
            spec, request = config["positives"][name], documents[f"{name}.request"]
            producer = spec["producer_commit"]
            _require(re.fullmatch(r"[0-9a-f]{40}", producer) is not None
                     and request["producer_git"] == producer, "Positive producer pin")
            _require(_git(repo_root, "rev-parse", f"{producer}^{{commit}}").decode().strip() == producer,
                     "Missing producer commit")
            snapshot = {p: h for p, h in request["sources"].items() if p.startswith("src/")}
            _require(len(snapshot) == config["controller_src_count"] == 45, "Incomplete controller snapshot")
            sources.append(snapshot)
        _require(sources[0] == sources[1], "Positive controller src/ snapshots differ")
        paths = _git(repo_root, "ls-tree", "-r", "--name-only", BASE_COMMIT, "--", "src/").decode().splitlines()
        _require(set(paths) == set(sources[0]), "Base controller inventory differs")
        for path, digest in sources[0].items():
            _require(_sha(_git(repo_root, "show", f"{BASE_COMMIT}:{path}")) == digest,
                     f"Base controller blob differs: {path}")

        for name in NATIVE:
            positive = name != "negative"
            spec = config["positives"][name] if positive else config["negative"]
            request, result, record = (documents[f"{name}.{kind}"] for kind in ("request", "result", "record"))
            dt, steps = spec["dt_s"], spec["native_steps"]
            _require(dt == (0.001 if name == "1ms" else 0.002)
                     and type(steps) is int and steps > 0, "Invalid native specification")
            expected_config = dict(dt=dt, fixture="high_reach", policy="natural", preview=False,
                                   profile="baseline" if positive else "longer", tests=False)
            _require(request["config"] == result["config"] == expected_config, "Native config mismatch")
            _require(Path(pins[f"{name}.request"]["path"]).parent.as_posix() == spec["bundle"], "Bundle identity")
            _require(result["format_version"] == "natural_climbing_evidence_v1"
                     and result["physical_success"] is positive
                     and result["status"] == ("SUCCESS" if positive else "INCOMPLETE_NATURAL_ASCENT"),
                     f"Physical result/not-promoted invariant: {name}")
            _require(result["error"] is None and result["validation_problems"] == []
                     and result["training"] is False and result["checkpoints_loaded"] is False, "Invalid native receipt")
            _require(type(result["native_steps"]) is int and type(result["fatigue_updates"]) is int
                     and result["native_steps"] == result["fatigue_updates"] == steps, "Native/fatigue clock mismatch")
            metrics, fixture = result["physical_metrics"], result["fixture_inputs"]
            _require(metrics["available"] is True and metrics["errors"] == []
                     and metrics["model"]["root_actuator_count"] == 0
                     and metrics["model"]["timestep_s"] == fixture["timestep_s"] == dt, "Native model/clock")
            source, actions = metrics["source"], metrics["actions"]
            _require(source["native_intervals"] + actions["native_intervals"] == steps
                     and source["start_time_s"] == 0.
                     and source["end_time_s"] == actions["start_time_s"], "Native phase clocks")
            for phase in (source, actions):
                count = phase["native_intervals"]
                _require(type(count) is int and count > 0 and phase["finite_samples"] == count
                         and phase["compiled_limits_changed"] is False, "Incomplete native metrics")
                _require(_near(phase["end_time_s"] - phase["start_time_s"], count * dt), "Native dt clock")
                for field in ("clock_errors", "unavailable_intervals", "warning_count_max", "external_force_max_abs",
                              "root_actuation_max_abs", "motor_violation_max_Nm", "rom_violation_max_rad"):
                    _require(_number(phase[field]) == 0, f"Native guard metric: {field}")
                for field, cap in (("root_linear_speed_max_m_s", .1), ("root_angular_speed_max_rad_s", .5),
                                   ("hinge_speed_max_rad_s", 1.)):
                    _require(0 <= _number(phase[field]) <= cap, f"Native speed metric: {field}")
            _require(result["initial_static"]["success"] is True
                     and result["initial_static"]["steps"] == source["native_intervals"], "Source hold")
            _require(fixture["route"] == ROUTE and fixture["model_xml_sha256"] == pins[f"{name}.xml"]["sha256"]
                     and _sha(fixture["mjcf_xml"].encode()) == pins[f"{name}.xml"]["sha256"], "Fixture XML/route link")
            _require(record["format_version"] == "native_sparse_skill_v1" and record["dt_s"] == dt
                     and record["profile_name"] == fixture["profile"]["name"] == expected_config["profile"]
                     and record["model_xml_sha256"] == pins[f"{name}.xml"]["sha256"]
                     and record["trajectory_sha256"] == pins[f"{name}.npz"]["sha256"]
                     and record["wrapper_stats"]["step_calls"] == steps
                     and record["interpolation"] is False and record["full_dynamics_checkpoint"] is False
                     and record["status"] == result["status"], "Record XML/NPZ/clock links")
            moves, boundaries = result["moves"], result["boundaries"]
            _require(len(moves) == len(boundaries) == len(record["move_boundaries"]) == (4 if positive else 1),
                     "Move/boundary count")
            previous_time = source["end_time_s"]
            for index, (move, boundary, saved) in enumerate(zip(moves, boundaries, record["move_boundaries"])):
                limb, target = ROUTE[index]
                _require(move["moving_limb"] == saved["limb"] == limb and move["target"] == saved["target"] == target
                         and saved["move_index"] == boundary["move_index"] == index, "Move order/identity")
                _require(all(boundary[k] is True for k in ("initial_state_equal", "final_state_equal", "reference_identity")),
                         "Inexact state/reference boundary")
                _require(boundary["initial_time_s"] == saved["time_s"] == previous_time == move["initial_integration_state"][0]
                         and boundary["final_time_s"] == move["final_integration_state"][0], "Boundary clock")
                _require(move["dt_s"] == dt and type(move["steps"]) is int and move["steps"] > 0
                         and _near(boundary["final_time_s"] - previous_time, move["steps"] * dt), "Move dt clock")
                if index:
                    _require(move["initial_integration_state"] == moves[index - 1]["final_integration_state"]
                             and move["incoming_reference"] == moves[index - 1]["final_reference"], "Continuation handoff")
                previous_time = boundary["final_time_s"]
                if positive:
                    ready = move["readiness"]
                    _require(move["success"] is True and move["status"] == "SUCCESS"
                             and ready["ready"] is True and _number(ready["duration"]) >= .5 - 1e-8
                             and _near(ready["time"], previous_time), "Move success/readiness")
                    if limb.endswith("HAND"):
                        events = move["events"]
                        selected = [[(i, e) for i, e in enumerate(events) if e.get(key) == value]
                                    for key, value in (("event", "RELEASED"), ("phase", "SOURCE_PEEL"),
                                                       ("event", "SOURCE_SEPARATED"), ("phase", "THREE_POINT"))]
                        _require(all(len(items) == 1 for items in selected), "Missing hand peel evidence")
                        (ri, release), (pi, peel), (si, separated), (ti, support) = [items[0] for items in selected]
                        _require(ri < pi < si < ti and separated["limb"] == limb and separated["source"] == move["source"]
                                 and type(separated["applied_contact_count"]) is int and separated["applied_contact_count"] == 0
                                 and _number(separated["endpoint_gap_m"]) > .0002
                                 and release["step"] == peel["step"] < separated["step"] == support["step"]
                                 and release["time_s"] == peel["time_s"] < separated["time_s"] == support["time_s"]
                                 and 0 < separated["time_s"] - release["time_s"] <= .5 + 1e-8
                                 and _near(separated["time_s"] - release["time_s"],
                                           (separated["step"] - release["step"]) * dt), "Invalid hand peel separation")
                else:
                    _require(move["success"] is False and move["status"] == "REACH_INFEASIBLE"
                             and move["phases"][-1] == "REACH" and move["readiness"]["ready"] is False,
                             "Negative was promoted")
            _require(previous_time == actions["end_time_s"] == result["final_measurement"]["time_s"]
                     and sum(m["steps"] for m in moves) == actions["native_intervals"], "Final native clock")
            rise = result["final_measurement"]["pelvis_world_m"][2] - result["initial_measurement"]["pelvis_world_m"][2]
            _require(_near(rise, result["actual_pelvis_rise_m"]), "Measured pelvis rise")
            if positive:
                _require(rise >= .08 and result["final_measurement"]["contacts_valid"] is True
                         and result["final_measurement"]["contacts"] == dict(ROUTE)
                         and _number(result["visible_wall_clearance_min_m"]) >= 0, "Positive endpoint")
                summary = milestone["positive"][spec["bundle"]]
                _require(summary["result_sha256"] == pins[f"{name}.result"]["sha256"]
                         and summary["producer_git"] == spec["producer_commit"] and summary["dt_s"] == dt
                         and summary["native_steps"] == steps and summary["actual_pelvis_rise_m"] == result["actual_pelvis_rise_m"]
                         and summary["native_duration_s"] == previous_time, "Milestone positive links")

        baseline = documents["2ms.result"]["fixture_inputs"]
        for name in ("1ms", "negative"):
            fixture = documents[f"{name}.result"]["fixture_inputs"]
            _require(all(fixture[k] == baseline[k] for k in ("scene", "route", "world_design_profile",
                                                           "source_compression_m", "source_tangential_offset_m")),
                     "Fixed scene/world changed")
        profile = documents["negative.result"]["fixture_inputs"]["profile"]
        _require(set(profile) == set(baseline["profile"]), "Negative profile fields differ")
        for key, value in baseline["profile"].items():
            if key != "name":
                factor = 1.05 if key in ("upper_arm_length", "forearm_length", "thigh_length", "shin_length") else 1.
                _require(_near(profile[key], value * factor), "Negative is not the +5% morphology")
        negative = milestone["morphology_negative"]
        _require(negative["result_sha256"] == pins["negative.result"]["sha256"]
                 and negative["path"] == str(historical / pins["negative.result"]["path"])
                 and negative["native_steps"] == config["negative"]["native_steps"]
                 and negative["status"] == "REACH_INFEASIBLE" and negative["phase"] == "REACH", "Milestone negative link")
        _require(milestone["format_version"] == "natural_climbing_milestone_v1"
                 and milestone["physical_milestone_met"] is True and milestone["visual_naturalness_verified"] is False
                 and milestone["same_fixed_world_across_profiles"] is True and milestone["timestep_same_controller_sources"] is True
                 and milestone["gpu_backend"]["used_for_acceptance"] is False
                 and set(milestone["positive"]) == {s["bundle"] for s in config["positives"].values()}, "Milestone scope")
        _require(_near(milestone["pelvis_rise_difference_m"], abs(documents["2ms.result"]["actual_pelvis_rise_m"]
                                                               - documents["1ms.result"]["actual_pelvis_rise_m"])), "Timestep rise link")

        for view in VIEWS:
            report, result, request = (documents[f"{view}.{kind}"] for kind in ("report", "result", "request"))
            identity, timing = report["input_identity"], report["video_alignment"]
            _require(result["physical_success"] is False and result["native_steps"] == result["native_episodes"] == 0
                     and result["guard_violations"] == [] and result["display"] == report, "Render receipt scope/link")
            _require(identity["input"] == request["config"]["input"] == str(historical / config["positives"]["2ms"]["bundle"])
                     and request["config"]["view"] == report["view"] == view
                     and identity["record_sha256"] == pins["2ms.record"]["sha256"]
                     and identity["model_xml_sha256"] == pins["2ms.xml"]["sha256"]
                     and identity["trajectory_sha256"] == pins["2ms.npz"]["sha256"]
                     and identity["trajectory_hash_checked_against_metadata"] is True
                     and report["record_metadata"] == documents["2ms.record"], "Video input identity")
            _require(report["scene_only"] is True and report["sidebar"] is None and report["resolution"] == [1280, 720]
                     and report["fps"] == 30 and report["physics_steps_executed"] == 0
                     and all(report[k] is False for k in ("dynamics_replayed", "forces_recomputed", "physics_certified", "check_only"))
                     and report["frame_cursor_fidelity_checked"] is True
                     and report["hidden_geoms"] == (["bench_wall_geom"] if view == "front" else []), "Scene-only video scope")
            for key in ("frame_cursor_time_s", "native_sample_indices", "saved_state_time_s"):
                _require(report[key] == documents["rear.report"][key] and len(report[key]) == report["frame_count"] == 1436,
                         "Video frame cursors differ")
            cursors, saved = report["frame_cursor_time_s"], report["saved_state_time_s"]
            _require(all(_near(t, i / 30) and 0 <= _number(s) <= t + 1e-8 for i, (t, s) in enumerate(zip(cursors, saved)))
                     and report["video_time_offset_s"] == 0., "Video cursor timing")
            duration = documents["2ms.result"]["physical_metrics"]["actions"]["end_time_s"]
            _require(report["native_duration_s"] == timing["native_duration_s"] == duration
                     and timing["verified"] is True and timing["decoded_frame_count"] == 1436 and timing["playback_speed"] == 1.
                     and _near(timing["duration_error_s"], abs(timing["encoded_duration_s"] - duration))
                     and timing["duration_error_s"] <= timing["maximum_duration_error_s"] == 1 / 30, "Video timing reference")
            probe = timing["ffprobe"]
            _require(probe["avg_frame_rate"] == probe["r_frame_rate"] == "30/1" and probe["codec_name"] == "h264"
                     and probe["pix_fmt"] == "yuv420p" and [probe["width"], probe["height"]] == [1280, 720]
                     and int(probe["nb_read_frames"]) == report["frame_count"]
                     and _near(float(probe["duration"]), timing["encoded_duration_s"]), "Stored ffprobe timing reference")
            video = milestone["videos"][view]
            _require(video["report_sha256"] == pins[f"{view}.report"]["sha256"]
                     and video["video_sha256"] == pins[f"{view}.video"]["sha256"]
                     and video["video"] == report["artifacts"]["video"] == str(historical / pins[f"{view}.video"]["path"])
                     and report["artifacts"]["report"] == str(historical / pins[f"{view}.report"]["path"])
                     and video["timing"] == timing and video["hidden_geoms"] == report["hidden_geoms"], "Milestone video links")

        regression, manifest = documents["regression"], documents["regression_manifest"]
        _require(regression["manifest"] == manifest and regression["complete"] is True
                 and regression["selected_checks_passed"] is True and regression["sources_unchanged"] is True
                 and all(regression[k] is False for k in ("full_suite_passed", "native_validation_passed", "native_validation_authorized"))
                 and regression["tests_run"] == regression["selected_count"] == 1059
                 and regression["failure_count"] == regression["error_count"] == regression["skipped_count"] == 0
                 and regression["errors"] == [] and manifest["all_source_sha256_before"] == regression["all_source_sha256_after"]
                 and manifest["selected_source_sha256"] == regression["selected_source_sha256_after"], "Selected regression summary")
        executed = []
        _require(len(regression["shards"]) == 58, "Regression shard count")
        for shard in regression["shards"]:
            result = shard["result"]
            _require(shard["process"]["returncode"] == 0 and shard["process"]["abort_reason"] is None
                     and result["ok"] is True and result["tests_run"] == len(result["executed_ids"])
                     and shard["selected_ids"] == result["executed_ids"]
                     and all(result[k] == [] for k in ("failures", "errors", "skips", "expected_failures",
                                                       "unexpected_successes", "guard_violations")), "Regression shard failure")
            executed.extend(result["executed_ids"])
        _require(len(executed) == len(set(executed)) == 1059, "Regression executed IDs/count")
        link = milestone["regression"]
        _require(link["sha256"] == pins["regression"]["sha256"] and link["tests_run"] == 1059
                 and link["path"] == str(historical / pins["regression"]["path"])
                 and link["selected_checks_passed"] is True and link["full_repository_suite_passed"] is False, "Milestone regression link")
        return dict(format_version="macro2_baseline_audit_v1", audit_passed=True, base_commit=BASE_COMMIT,
                    artifact_root=str(root), files_verified=len(pins), controller_src_files=45,
                    historical_positive_steps={n: documents[f"{n}.result"]["native_steps"] for n in ("2ms", "1ms")},
                    morphology_negative_promoted=False, selected_regression_tests=1059, scene_only_views=list(VIEWS),
                    fresh_native_verification=False, naturalness_certified=False,
                    scope="Historical byte/provenance and recorded-claim consistency audit only; no physics, training, rendering or video decoding.",
                    limits=["Only pinned files and their selected journal links are audited.",
                            "NPZ/video bytes are hashed, not loaded/decoded; timing is archived metadata.",
                            "Git base blobs, not current worktree controller files, are compared.",
                            "Prior-ledger digest reference is linked, not independently rehashed."],
                    artifacts=config["artifacts"])
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError(f"Invalid baseline schema: {exc}") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, default=DEFAULT_ARTIFACT_ROOT)
    parser.add_argument("--output", required=True, type=Path, help="New file directly under this worktree's outputs/")
    args = parser.parse_args(argv)
    try:
        output = args.output.absolute()
        directory = ROOT / "outputs"
        _require(output.parent.resolve() == directory and directory.resolve() == directory
                 and not output.exists() and not output.is_symlink(), "Output must be a new local worktree outputs/ file")
        _require(not directory.is_relative_to(args.artifact_root.resolve()), "Output cannot be inside the artifact root")
        report = verify_baseline(args.artifact_root)
        text = json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n"
        directory.mkdir(exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            stream.write(text)
        print(f"Baseline audit PASS: {report['files_verified']} files, 45 controller sources, 2 historical positives, "
              f"1 negative retained, 3 views, 1059 selected checks; no fresh native/naturalness certification. {output}")
        return 0
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"Baseline audit FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
