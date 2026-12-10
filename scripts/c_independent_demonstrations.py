"""Bounded 2 ms C teacher capture and open-loop replay (no fitting).

Load a directory or its manifest.json using a trusted *manifest* SHA-256. The
manifest pins data.npz, array schemas, physical cases and terminal outcomes.
Arrays are lane-major. ``present`` distinguishes actual ticks from padding;
``valid`` is for BC only (qualified lane, exact current and previous labels).
``snapshot__*`` are pre-action carrier inputs, ``teacher__*`` are the exact
teacher command, and ``trace__*`` records post-action outcomes. RF contact
arrays are [lane,time,solve,tread], in applied/endpoint/current and source/dest
order. ``stage__*`` masks identify eligible pre-action curriculum rows, not
extra trajectories. The case's ``stage_ticks`` records the first row or null.
Optional snapshot metadata: previous_action (the prior normalized command,
zero at entry); optional audit arrays with teacher__/trace__ prefixes must
also be lane/time aligned. Replay needs the post-tick qpos, qvel, time, and
episode metrics. Its full/partial status is coverage, not a parity verdict.
Discard padding and noneligible rows when sampling.

Validation is CPU-only. Collection/replay require separately approved GPU
execution and --allow-gpu. Final banks additionally require --allow-final.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import re
import zipfile

import numpy as np


BANKS = ("train", "development", "final")
FAMILIES = ("connected", "improved_release")
PRESS_N = dict(zip(BANKS, ((88.5, 91.), (89., 91.5), (89.5, 92.)), strict=True))
VERSION = "c_independent_demonstrations_v1"
SPLIT = "physical_condition_same_model_geometry_not_geometry_holdout"
LAYOUT = "c_connected_high_step"
DT, MAX_TICKS = .002, 4150
DATA = "data.npz"
STAGES = ("source", "unloaded", "separated", "above", "destination_touch", "destination_loaded")
# Keep validation usable without importing JAX or MuJoCo.
INTEGRATION = ("time", "qpos", "qvel", "act", "history", "qacc_warmstart", "plugin_state", "ctrl",
               "qfrc_applied", "xfrc_applied", "eq_active", "mocap_pos", "mocap_quat", "userdata")
CONTACT = ("anchors", "active_eq", "stamina", "violation_s", "cooldown_s", "support_s", "bad")
TASK = ("full_reference_n", "initial_source_n", "unload_ticks", "separated_ticks", "separated",
        "destination_loaded", "stable_ticks")
SNAPSHOT = (*INTEGRATION, *CONTACT, *TASK)
OUTCOME = ("done", "success", "failure", "operational_abort", "terminated", "phase", "phase_after")
COMMAND = ("reference", "rate", "feedforward_nm", "grip", "control", "press_estimate_n", "support_updated")
REQUIRED = {"obs", "action", "valid", "present", "representable", "previous_representable",
            *(f"snapshot__{k}" for k in SNAPSHOT), *(f"trace__{k}" for k in OUTCOME),
            *(f"teacher__{k}" for k in COMMAND), *(f"stage__{k}" for k in STAGES)}
LIMIT = 256 * 1024**2


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _json_bytes(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def _json_read(raw):
    def pairs(items):
        out = dict(items)
        _require(len(out) == len(items), "Duplicate manifest key")
        return out

    def real(value):
        out = float(value)
        _require(math.isfinite(out), "Nonfinite manifest number")
        return out

    return json.loads(raw, object_pairs_hook=pairs, parse_float=real, parse_constant=real)


def _read(path, limit):
    _require(not path.is_symlink() and path.is_file(), f"Missing or unsafe bundle file: {path}")
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    _require(len(raw) <= limit, f"Bundle file too large: {path}")
    return raw


def _bank(bank, allow_final):
    _require(bank in BANKS, "Unknown demonstration bank")
    _require(bank != "final" or allow_final is True, "Final bank requires explicit access")


def case_key(model_sha256, condition):
    """Physical identity excludes lane, ID, random seed, bank and task family."""
    condition = dict(condition, prep_press_n=float(condition["prep_press_n"]))
    return sha256(_json_bytes(dict(model_sha256=model_sha256, condition=condition))).hexdigest()


def _schema(arrays):
    return {k: dict(dtype=a.dtype.str, shape=list(a.shape)) for k, a in arrays.items()}


def _validate(manifest, arrays, *, allow_final):
    _require(isinstance(manifest, dict) and manifest.get("version") == VERSION, "Unknown manifest schema")
    bank, family, model = (manifest.get(k) for k in ("bank", "family", "model_sha256"))
    _bank(bank, allow_final)
    _require(family in FAMILIES and _digest(model), "Invalid family or model SHA-256")
    _require(manifest.get("dt_s") == DT and manifest.get("split") == SPLIT, "Invalid cadence or split scope")
    _require(REQUIRED <= arrays.keys() and manifest.get("arrays") == _schema(arrays), "Wrong array schema")
    present = arrays["present"]
    _require(present.ndim == 2 and 1 <= present.shape[0] <= 2 and 1 <= present.shape[1] <= MAX_TICKS,
             "Invalid lane/time dimensions")
    lanes, ticks = present.shape
    for k, a in arrays.items():
        _require(re.fullmatch(r"[a-zA-Z0-9_]+", k) and
                 (k in REQUIRED or k.startswith(("snapshot__", "teacher__", "trace__"))) and
                 a.shape[:2] == (lanes, ticks) and a.dtype.kind in "bifu" and a.dtype.itemsize <= 8,
                 f"Invalid array: {k}")
    bool_keys = ("present", "valid", "representable", "previous_representable", "snapshot__bad",
                 "snapshot__separated", "snapshot__destination_loaded", "teacher__support_updated",
                 "trace__done", "trace__success", "trace__operational_abort", "trace__terminated",
                 *(f"stage__{k}" for k in STAGES))
    _require(all(arrays[k].dtype.kind == "b" and arrays[k].shape == present.shape for k in bool_keys),
             "Invalid boolean mask")
    _require(all(arrays[k].dtype.kind in "ui" and arrays[k].shape == present.shape for k in
                 ("trace__failure", "trace__phase", "trace__phase_after", "snapshot__unload_ticks",
                  "snapshot__separated_ticks", "snapshot__stable_ticks")), "Invalid outcome/counter dtype or shape")
    obs, action = arrays["obs"], arrays["action"]
    _require(obs.ndim == 3 and obs.shape[2] > 0 and obs.dtype.kind == "f" and
             action.shape == (*present.shape, 56) and action.dtype.kind == "f", "Invalid obs or action ABI")
    for key, width in (("snapshot__qpos", 34), ("snapshot__qvel", 33),
                       ("teacher__reference", 27), ("teacher__rate", 27), ("teacher__feedforward_nm", 27),
                       ("teacher__control", 27), ("teacher__grip", 2), ("snapshot__previous_action", 56),
                       ("trace__qpos_after", 34), ("trace__qvel_after", 33)):
        if key in arrays:
            _require(arrays[key].shape == (*present.shape, width) and arrays[key].dtype.kind == "f", f"Invalid {key}")
    for k, kind in (("trace__rf_normal_n", "f"), ("trace__rf_gap_m", "f"), ("trace__rf_manifolds", "iu")):
        if k in arrays:
            _require(arrays[k].shape == (*present.shape, 3, 2) and arrays[k].dtype.kind in kind, f"Invalid {k}")
    if "trace__episode_metrics" in arrays:
        names = manifest.get("episode_metric_names")
        metrics = arrays["trace__episode_metrics"]
        _require(isinstance(names, list) and all(isinstance(k, str) and k for k in names) and
                 len(set(names)) == len(names) and metrics.shape == (*present.shape, len(names)) and
                 metrics.dtype.kind == "f", "Invalid teacher metric names or shape")
    if "trace__time_after" in arrays:
        after = arrays["trace__time_after"]
        _require(after.shape == present.shape and after.dtype.kind == "f", "Invalid post-tick clock shape")
    _require(all(arrays[k].shape == present.shape and arrays[k].dtype.kind == "f" for k in
                 ("snapshot__time", "snapshot__full_reference_n", "snapshot__initial_source_n",
                  "teacher__press_estimate_n")), "Invalid time, load or press scalar")
    _require(not (present[:, 1:] & ~present[:, :-1]).any(), "Noncontiguous trajectory")
    _require(np.array_equal(arrays["teacher__support_updated"], present & (np.arange(ticks) % 5 == 0)),
             "Support updates are not aligned to 10 ms")
    adjacent = present[:, 1:]
    for k in ("qpos", "qvel", "time"):
        key = f"trace__{k}_after"
        if key in arrays:
            _require(np.array_equal(arrays[key][:, :-1][adjacent], arrays[f"snapshot__{k}"][:, 1:][adjacent],
                                    equal_nan=True), f"Post-tick {k} does not match next pre-action snapshot")
    exact, previous = arrays["representable"], arrays["previous_representable"]
    _require(not ((exact | previous) & ~present).any(), "Labels on padding")
    _require(np.array_equal(previous[:, :1], present[:, :1]) and
             np.array_equal(previous[:, 1:], exact[:, :-1] & present[:, 1:]), "Previous-label mask is inconsistent")
    _require(np.isfinite(action[exact]).all() and (np.abs(action[exact]) <= 1.).all(), "Invalid representable action")
    if "snapshot__previous_action" in arrays:
        pa = arrays["snapshot__previous_action"]
        _require((pa[:, 0] == 0.).all() and np.array_equal(pa[:, 1:][previous[:, 1:]],
                 action[:, :-1][previous[:, 1:]]), "Wrong previous action")

    cases = manifest.get("cases")
    _require(isinstance(cases, list) and len(cases) == lanes, "Need one case record per lane")
    ids, keys = set(), set()
    for lane, case in enumerate(cases):
        _require(isinstance(case, dict) and type(case.get("lane")) is int and case["lane"] == lane and
                 type(case.get("case_id")) is int and case["case_id"] not in ids, "Invalid lane or case ID")
        condition = case.get("condition")
        _require(isinstance(condition, dict) and set(condition) == {"layout", "moving_limb", "source_hold",
                 "destination_hold", "retained_holds", "prep_press_n"} and condition["layout"] == LAYOUT and
                 condition["moving_limb"] == "RIGHT_FOOT" and
                 all(isinstance(condition[k], str) and condition[k] for k in ("source_hold", "destination_hold")) and
                 condition["source_hold"] != condition["destination_hold"] and
                 isinstance(condition["retained_holds"], list) and len(condition["retained_holds"]) == 3 and
                 all(isinstance(k, str) and k for k in condition["retained_holds"]) and
                 type(condition["prep_press_n"]) in (int, float) and condition["prep_press_n"] in PRESS_N[bank],
                 "Case physical condition does not belong to this bank")
        key = case_key(model, condition)
        _require(case.get("physical_key") == key and key not in keys, "Invalid or duplicate physical key")
        ids.add(case["case_id"])
        keys.add(key)
        active = int(present[lane].sum())
        qualified = case.get("qualified")
        _require(type(case.get("ticks")) is int and case["ticks"] == active and type(qualified) is bool,
                 "Case tick count or qualification is invalid")
        if active:
            at = (lane, active - 1)
            failure = int(arrays["trace__failure"][at])
            outcome = ("operational_abort" if arrays["trace__operational_abort"][at] else
                       "failure" if failure else "success" if arrays["trace__success"][at] else "timeout")
            _require(not arrays["trace__done"][lane, :active - 1].any() and arrays["trace__done"][at],
                     "Trajectory stopped before its terminal tick")
            _require(np.allclose(np.diff(arrays["snapshot__time"][lane, :active]), DT, rtol=0., atol=2e-6),
                     "Snapshot clock is not 2 ms contiguous")
        else:
            failure, outcome = 0, "admission_rejected"
        _require(case.get("outcome") == outcome and type(case.get("failure_code")) is int and
                 case["failure_code"] == failure and (not qualified or outcome == "success") and
                 case.get("success_time_s") == (active * DT if outcome == "success" else None), "Case outcome mismatch")
        expected = present[lane] & exact[lane] & previous[lane] & qualified
        _require(np.array_equal(expected, arrays["valid"][lane]), "BC validity includes failed or inexact frames")
        stages = case.get("stage_ticks")
        _require(isinstance(stages, dict) and stages.keys() == set(STAGES), "Invalid stage eligibility map")
        for stage in STAGES:
            mask = arrays[f"stage__{stage}"][lane]
            eligible = np.flatnonzero(mask)
            first = int(eligible[0]) if eligible.size else None
            _require(not (mask & (~present[lane] | ~previous[lane] | arrays["snapshot__bad"][lane])).any() and
                     (qualified or first is None) and stages[stage] == first and
                     (first is None or type(stages[stage]) is int), f"Inconsistent stage: {stage}")
    usable = arrays["valid"] | np.logical_or.reduce([arrays[f"stage__{s}"] for s in STAGES])
    for k, a in arrays.items():
        if k.startswith(("snapshot__", "teacher__")) or k in ("obs", "action"):
            mask = usable if k.startswith("snapshot__") else arrays["valid"]
            _require(np.isfinite(a[mask]).all(), f"Nonfinite usable values in {k}")
    _require(not (arrays["snapshot__bad"] & arrays["valid"]).any(), "Bad dynamics in valid BC data")


def load_bundle(path, *, expected_sha256, allow_final=False):
    """Load and validate a pinned manifest and its numeric arrays; no physics imports."""
    _require(_digest(expected_sha256), "Expected a pinned manifest SHA-256")
    path = Path(path)
    _require(not path.is_symlink(), "Symlink bundle path")
    path = path / "manifest.json" if path.is_dir() else path
    raw = _read(path, 1024**2)
    _require(sha256(raw).hexdigest() == expected_sha256, "Manifest SHA-256 mismatch")
    manifest = _json_read(raw)
    _require(isinstance(manifest, dict) and manifest.get("version") == VERSION, "Unknown manifest schema")
    _bank(manifest.get("bank"), allow_final)
    data, schemas = manifest.get("data"), manifest.get("arrays")
    _require(isinstance(data, dict) and data.get("path") == DATA and _digest(data.get("sha256")) and
             isinstance(schemas, dict) and len(schemas) <= 128 and REQUIRED <= schemas.keys(), "Invalid data link or schema")
    raw = _read(path.parent / DATA, LIMIT)
    _require(sha256(raw).hexdigest() == data["sha256"], "Data SHA-256 mismatch")
    arrays = {}
    try:
        with zipfile.ZipFile(BytesIO(raw)) as archive:
            names = archive.namelist()
            _require(len(names) == len(schemas) and set(names) == {f"{k}.npy" for k in schemas} and
                     sum(x.file_size for x in archive.infolist()) <= LIMIT, "Unexpected/oversize NPZ members")
            for k, schema in schemas.items():
                member = archive.getinfo(f"{k}.npy")
                with archive.open(member) as stream:
                    version = np.lib.format.read_magic(stream)
                    _require(version in ((1, 0), (2, 0)), "Unsupported NPY version")
                    header = (np.lib.format.read_array_header_1_0 if version == (1, 0) else
                              np.lib.format.read_array_header_2_0)
                    shape, _, dtype = header(stream, max_header_size=4096)
                    _require(dtype.kind in "bifu" and dtype.itemsize <= 8 and
                             schema == dict(dtype=dtype.str, shape=list(shape)) and
                             math.prod(shape) * dtype.itemsize == member.file_size - stream.tell(), "Invalid NPY header")
                arrays[k] = np.load(BytesIO(archive.read(member)), allow_pickle=False, max_header_size=4096)
    except (zipfile.BadZipFile, OSError, EOFError) as exc:
        raise ValueError("Invalid NPZ payload") from exc
    _validate(manifest, arrays, allow_final=allow_final)
    return manifest, arrays


def write_bundle(path, manifest, arrays, *, allow_final=False):
    """Write into a new directory and return the digest to pin out of band."""
    manifest = dict(manifest, version=VERSION, dt_s=DT, split=SPLIT, arrays=_schema(arrays))
    _validate(manifest, arrays, allow_final=allow_final)
    path = Path(path)
    path.mkdir()
    with (path / DATA).open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    manifest["data"] = dict(path=DATA, sha256=sha256(_read(path / DATA, LIMIT)).hexdigest())
    raw = _json_bytes(manifest)
    with (path / "manifest.json").open("xb") as stream:
        stream.write(raw)
    return sha256(raw).hexdigest()


def check_case_split(train, development):
    """Check two validated manifests, without looking at frames or assigning random splits."""
    _require((train["bank"], development["bank"]) == ("train", "development") and
             train["model_sha256"] == development["model_sha256"], "Expected same-model train/development bundles")
    keys = lambda m: {case_key(m["model_sha256"], c["condition"]) for c in m["cases"]}
    _require(keys(train).isdisjoint(keys(development)), "Physical case appears in both banks")


def _teacher_snapshot(ep, separated_ticks, previous_action):
    s, t = ep.dynamics, ep.task
    return {**{k: getattr(s.data, k) for k in INTEGRATION}, **{k: getattr(s, k) for k in CONTACT},
            "full_reference_n": t.f0, "initial_source_n": t.initial_load, "unload_ticks": t.unload_ticks,
            "separated_ticks": separated_ticks, "separated": t.separated, "destination_loaded": ep.episode_metrics[:, 36] > 0.,
            "stable_ticks": ep.stable_ticks * (t.phase >= 3), "previous_action": previous_action}


def _stack_tape(tape):
    _require(bool(tape), "No live ticks: neither prepared source was admitted")
    arrays = {key: np.stack([row[key] for row in tape], axis=1) for key in tape[0]}
    padding = ~arrays["present"]
    for arr in arrays.values():
        arr[padding] = 0
    return arrays


def _finish_cases(teacher, final, arrays):
    report = teacher.curriculum_report
    by_id = {r["case_id"]: r for r in report["cases"]}
    metrics = np.asarray(final.episode_metrics)
    cases = []
    for lane, case_id in enumerate(report["initial_lane_cases"]):
        condition = dict(layout=LAYOUT, moving_limb="RIGHT_FOOT", prep_press_n=by_id[case_id]["prep_press_n"],
                         source_hold=teacher.cm.hold_ids[teacher.source], destination_hold=teacher.cm.hold_ids[teacher.destination],
                         retained_holds=[teacher.cm.hold_ids[i] for i in teacher.targets[:3]])
        ticks = int(arrays["present"][lane].sum())
        failure = int(final.failure[lane]) if ticks else 0
        outcome = ("admission_rejected" if not ticks else "operational_abort" if bool(final.operational_abort[lane])
                   else "failure" if failure else "success" if bool(final.success[lane]) else "timeout")
        m = dict(zip(teacher.metric_names, map(float, metrics[lane]), strict=True))
        # A success bit alone is not an admitted, continuous, loaded-source demonstration.
        connected = teacher.family == "connected"
        qualified = bool(outcome == "success" and all(map(math.isfinite, m.values())) and
                         m["full_reference_n"] > 0 and m["initial_source_n"] >= .8 * m["full_reference_n"] and
                         m["phase_resets"] == 0 and m["source_separated"] == 1 and m["separated_dwell_s"] >= .2 - 1e-6 and
                         m["source_normal_n"] == m["source_manifolds"] == 0 and m["source_gap_m"] > .0002 and
                         m["evaluated_phase"] == (4 if connected else 1) and
                         m["destination_loaded_latch"] == int(connected) and
                         ((m["destination_dwell_s"] >= 1. and m["destination_normal_n"] >= .12 * teacher.bw and
                           m["peak_touch_closing_mps"] <= .010) if connected else
                          m["destination_dwell_s"] == m["destination_normal_n"] == 0))
        arrays["valid"][lane] = qualified & arrays["present"][lane] & arrays["representable"][lane] & arrays["previous_representable"][lane]
        stages = {}
        for stage in STAGES:
            mask = arrays[f"stage__{stage}"][lane]
            mask &= qualified & arrays["present"][lane] & arrays["previous_representable"][lane]
            rows = np.flatnonzero(mask)
            stages[stage] = int(rows[0]) if rows.size else None
        cases.append(dict(lane=lane, case_id=case_id, physical_key=case_key(teacher.cm.model_sha256, condition),
                          condition=condition, ticks=ticks, outcome=outcome, failure_code=failure, qualified=qualified,
                          success_time_s=ticks * DT if outcome == "success" else None, stage_ticks=stages,
                          terminal_metrics={k: v if math.isfinite(v) else None for k, v in m.items()}))
    return cases


def collect(output, *, bank="train", family="connected", allow_final=False, allow_gpu=False):
    """Capture exactly the two physically prepared cases; never restart a lane."""
    _bank(bank, allow_final)
    _require(family in FAMILIES, "Unrecognized family")
    _require(allow_gpu is True, "Collection requires approved GPU execution and --allow-gpu")
    _require(not Path(output).exists(), "Output bundle already exists")
    import jax
    import jax.numpy as jp

    from boulder_v1.c_connected_fixture import build_connected_fixture
    from boulder_v1.c_contact_acceptance import registered
    from boulder_v1.c_core_connected_env import CCoreConnectedEnv
    from boulder_v1.c_independent_env import CIndependentEnv
    from boulder_v1.contact_curriculum import INTEGRATION_FIELDS

    _require(INTEGRATION == INTEGRATION_FIELDS, "Snapshot integration ABI changed")
    fixture = build_connected_fixture()
    teacher = CCoreConnectedEnv(fixture, 2, family=family, eval_bank=bank)
    _require(teacher.dt == DT and teacher.max_ticks == MAX_TICKS and teacher.substeps % 5 == 0,
             "Teacher timing differs from demonstration contract")
    # Only the isolated teacher object uses the canonical demonstration aim.
    teacher.landing_aim -= teacher.reg
    teacher.above -= teacher.reg
    initial = teacher.initial()
    i0 = jp.zeros(2, jp.int32)
    a0 = jp.zeros((2, 56), initial.dynamics.data.qpos.dtype)
    source = _teacher_snapshot(initial, i0, a0)
    student = CIndependentEnv(fixture, 2, family=family, eval_bank=bank, substeps=1, source_snapshots=source)
    task_template = student.from_snapshots(source).task
    _require(set(TASK) <= set(task_template._fields), "Carrier task does not expose the snapshot task ABI")
    tape = []

    def on_tick(row):
        tape.append({k: np.array(x, copy=True) for k, x in row.items()})

    def capture(carry, ep, nxt, result, command, measures):
        epoch, previous_action, previous_exact, separated_ticks = carry
        s, t = ep.dynamics, ep.task
        snapshot = _teacher_snapshot(ep, separated_ticks, previous_action)
        task = task_template._replace(**{k: snapshot[k] for k in TASK})
        obs = student.observe(s, epoch, previous_action, task)
        action, exact = student.encode_teacher(s.data.qpos, command["reference"], command["feedforward_nm"], command["grip"])
        live = ~ep.done
        exact &= live & ~s.bad & ~command["controller_invalid"] & jp.isfinite(action).all(1) & (jp.abs(action) <= 1.).all(1)
        action = jp.where(exact[:, None], action, 0.)
        pre_load, pre_gap = epoch.landing[:, :2], epoch.landing[:, 2:4]
        pre_m = epoch.manifold_count[:, 3, jp.asarray([teacher.source, teacher.destination])]
        clear = (pre_load[:, 0] == 0.) & (pre_gap[:, 0] > .0002) & (pre_m[:, 0] == 0) & t.separated
        quiet_clear = clear & (separated_ticks >= round(.20 / DT) + 1)
        center, sole = teacher._sole(s.data)
        dest_touch = (t.phase >= 3) & quiet_clear & (pre_m[:, 1] > 0)
        stages = dict(source=(ep.ticks == 0) & epoch.foot_support[:, 1, teacher.source] & (pre_load[:, 0] >= .8 * t.f0),
                      unloaded=(t.phase <= 1) & (t.unload_ticks >= round(.1 / DT) + 1) &
                               (pre_load[:, 0] < .20 * t.f0) & (pre_m[:, 0] > 0),
                      separated=quiet_clear, above=(t.phase == 3) & quiet_clear & (pre_gap[:, 1] > .0002) &
                            (pre_m[:, 1] == 0) & (jp.linalg.norm(center - teacher.above, axis=1) <= .012),
                      destination_touch=dest_touch,
                      destination_loaded=dest_touch & snapshot["destination_loaded"] &
                            epoch.foot_support[:, 1, teacher.destination] & (pre_load[:, 1] >= .12 * teacher.bw) &
                            registered(jp, center, sole, teacher.dest, teacher.rot))
        next_data = nxt.dynamics.data
        trace = {**{k: getattr(nxt, k) for k in OUTCOME if k not in ("phase", "phase_after")},
                 **{k: jp.swapaxes(v, 0, 1) for k, v in measures.items()},
                 "phase": t.phase, "phase_after": nxt.task.phase, "episode_metrics": nxt.episode_metrics,
                 "qpos_after": next_data.qpos, "qvel_after": next_data.qvel, "time_after": next_data.time,
                 "grip_release_reason": result.release_reason, "grip_acquired": result.acquired}
        jax.debug.callback(on_tick, dict(obs=obs, action=action, present=live, representable=exact,
                           previous_representable=live & previous_exact, valid=jp.zeros_like(live),
                           **{f"snapshot__{k}": v for k, v in snapshot.items()},
                           **{f"teacher__{k}": v for k, v in command.items()},
                           **{f"trace__{k}": v for k, v in trace.items()},
                           **{f"stage__{k}": v & live & ~s.bad & ~epoch.bad for k, v in stages.items()}), ordered=True)
        settled = (measures["rf_normal_n"][..., 0] == 0.).all(0) & (measures["rf_gap_m"][..., 0] > .0002).all(0)
        settled &= (measures["rf_manifolds"][..., 0] == 0).all(0) & nxt.task.separated & live
        return result.current, action, exact, jp.where(settled, separated_ticks + 1, 0)

    @jax.jit
    def run(ep):
        s = ep.dynamics
        e = teacher.owner.measure(s.data, s.active_eq, s.data.qvel)
        def advance(_, carry):
            return teacher._step(carry[0], jp.zeros((2, 40), s.data.qpos.dtype), capture=capture, capture_state=carry[1])
        final, _ = jax.lax.fori_loop(0, teacher.horizon_steps, advance, (ep, (e, a0, jp.ones(2, bool), i0)))
        return final

    with jax.default_matmul_precision("highest"):
        final = jax.block_until_ready(run(initial))
        jax.effects_barrier()
    arrays = _stack_tape(tape)
    manifest = dict(bank=bank, family=family, model_sha256=fixture.cm.model_sha256,
                    cases=_finish_cases(teacher, final, arrays), episode_metric_names=list(teacher.metric_names),
                    teacher=dict(cadence_s=.1, support_update_s=.01, pose_press_arg_n=0., aim="landing_aim-reg,above-reg"))
    return write_bundle(output, manifest, arrays, allow_final=allow_final)


def replay(manifest, arrays, *, allow_final=False, allow_gpu=False, motor_targets=False, hold_ticks=1,
           start_stage="source"):
    """Replay from the true source, never resetting to intermediate teacher states.

    motor_targets re-encodes recorded absolute motor targets relative to the
    replay's current measured joints. It does not run teacher IK or feedback.
    """
    bank = manifest["bank"]
    _bank(bank, allow_final)
    _require(allow_gpu is True, "Replay requires approved GPU execution and --allow-gpu")
    keys = ("trace__qpos_after", "trace__qvel_after", "trace__time_after", "trace__episode_metrics")
    _require(all(k in arrays for k in keys), "Replay requires captured post-tick audit fields")
    import jax
    import jax.numpy as jp

    from boulder_v1.c_connected_fixture import build_connected_fixture
    from boulder_v1.c_independent_env import CIndependentEnv, motor_command

    fixture = build_connected_fixture()
    _require(fixture.cm.model_sha256 == manifest["model_sha256"], "Replay model SHA-256 mismatch")
    name = manifest["episode_metric_names"]
    metric_index = [name.index(k) for k in ("source_normal_n", "destination_normal_n")]
    worlds = len(manifest["cases"])
    _require(start_stage in STAGES,"Unsupported replay start stage")
    start_ticks = [r["stage_ticks"][start_stage] for r in manifest["cases"]] if start_stage!="source" else [0]*worlds
    _require(all(k is not None for k in start_ticks),"Replay start stage is not available in all lanes")
    source = {k.removeprefix("snapshot__"): v[np.arange(worlds),start_ticks]
              for k,v in arrays.items() if k.startswith("snapshot__")}
    absolute = np.arange(arrays["present"].shape[1])[None] + np.asarray(start_ticks)[:,None]
    valid_range = absolute < arrays["present"].shape[1]
    at = (np.arange(worlds)[:,None],np.minimum(absolute,arrays["present"].shape[1]-1))
    arrays = {k:v[at] for k,v in arrays.items()}
    eligible = np.logical_and.accumulate(arrays["representable"] & arrays["present"] & valid_range,axis=1)
    env = CIndependentEnv(fixture,worlds,family=manifest["family"],eval_bank=bank,substeps=1,source_snapshots=source)
    _require(type(hold_ticks) is int and hold_ticks in (1,2,5,10,25,50), "Unsupported replay hold")

    @jax.jit
    def run(state, inputs):
        def tick(carry, inputs):
            ep, previous = carry
            index, recorded, ref, ff, grip, keep = inputs
            encoded, exact = env.encode_teacher(ep.dynamics.data.qpos,ref,ff,grip) if motor_targets else (recorded,keep)
            requested = jp.where((index%hold_ticks)==0,encoded,previous)
            applicable = keep & (exact | ((index%hold_ticks)!=0))
            ep = ep._replace(done=ep.done|~applicable)
            nxt = env.step(ep,requested)
            d = nxt.dynamics.data
            epoch = env.owner.measure(d,nxt.dynamics.active_eq,d.qvel)
            return (nxt,requested),(ep.obs,d.qpos,d.qvel,d.time,d.ctrl,epoch.landing[:,:2],~ep.done,nxt.done,
                                   nxt.success,nxt.failure,nxt.operational_abort,nxt.episode_metrics)
        return jax.lax.scan(tick,(state,jp.zeros_like(state.previous_action)),inputs)[1]

    end = int(eligible.sum(1).max())
    _require(end>0 and bool(eligible[:,0].all()), "Capture has no common admissible action prefix")
    with jax.default_matmul_precision("highest"):
        start = env.from_snapshots(source)
        tape = tuple(jp.asarray(arrays[k][:,:end].swapaxes(0,1)) for k in
                     ("action","teacher__reference","teacher__feedforward_nm","teacher__grip"))
        traced = tuple(np.asarray(v).swapaxes(0,1) for v in run(start,(jp.arange(end),*tape,jp.asarray(eligible[:,:end].T))))
        @jax.jit
        def mapped(q,v,a):
            return motor_command(q[...,env.qadr],v[...,env.vadr],a,env.ranges,env.kp,env.kd,
                                 env.gear,env.owner.lower,env.owner.upper)
        one_step = np.asarray(mapped(arrays["snapshot__qpos"],arrays["snapshot__qvel"],arrays["action"]))
    reports = []
    for lane, case in enumerate(manifest["cases"]):
        count = int(eligible[lane].sum())
        obs,qpos,qvel,time,ctrl,loads,active,done,success,failure,abort,metrics = (v[lane] for v in traced)
        ran = int(active.sum())
        suffix_ticks = case["ticks"]-start_ticks[lane]
        report = dict(case_id=case["case_id"],teacher_outcome=case["outcome"],teacher_ticks=case["ticks"],
                      start_tick=start_ticks[lane],teacher_remaining_ticks=suffix_ticks,
                      exact_prefix_ticks=count,teacher_same_state_control_error=float(np.max(np.abs(
                          one_step[lane,:count]-arrays["teacher__control"][lane,:count]))))
        reports.append(report)
        def error(actual, target):
            if not ran:
                return None
            diff = actual[:ran] - target[:ran]
            return float(np.abs(diff).max()) if np.isfinite(diff).all() else None
        measured_loads = arrays["trace__episode_metrics"][lane][:, metric_index]
        if "trace__rf_normal_n" in arrays:
            measured_loads = arrays["trace__rf_normal_n"][lane, :, 2]  # compare current solve with current solve
        terminal = max(0,ran-1)
        report.update(status="full" if ran == suffix_ticks else "partial", replay_ticks=ran,
                      replay_done=bool(done[terminal]), replay_success=bool(success[terminal]), replay_failure=int(failure[terminal]),
                      replay_operational_abort=bool(abort[terminal]),
                      replay_success_time_s=ran * DT if success[terminal] else None,
                      replay_metrics=dict(zip(env.metric_names,metrics[terminal].tolist(),strict=True)),
                      max_obs_error=error(obs, arrays["obs"][lane]), max_qpos_error=error(qpos, arrays["trace__qpos_after"][lane]),
                      max_qvel_error=error(qvel, arrays["trace__qvel_after"][lane]), max_clock_error_s=error(time, arrays["trace__time_after"][lane]),
                      max_control_error=error(ctrl, arrays["teacher__control"][lane]), max_rf_load_error_n=error(loads, measured_loads))
    return dict(bank=bank, family=manifest["family"], model_sha256=manifest["model_sha256"],
                mode="captured_motor_targets" if motor_targets else "recorded_normalized_actions",
                hold_ticks=hold_ticks, start_stage=start_stage, cases=reports)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    builder = commands.add_parser("collect", help="Capture the two fixed teacher cases on Warp")
    builder.add_argument("output", type=Path)
    builder.add_argument("--bank", choices=BANKS, default="train")
    builder.add_argument("--family", choices=FAMILIES, default="connected")
    builder.add_argument("--allow-gpu", action="store_true")
    for mode in ("validate", "replay"):
        command = commands.add_parser(mode)
        command.add_argument("path", type=Path)
        command.add_argument("--expected-sha256", required=True)
        if mode == "replay":
            command.add_argument("--allow-gpu", action="store_true")
            command.add_argument("--motor-targets", action="store_true", help="Re-encode captured absolute targets at the replay pose")
            command.add_argument("--hold-ticks", type=int, default=1)
            command.add_argument("--start-stage", choices=STAGES, default="source", help="Diagnostic suffix only if not source")
        else:
            command.add_argument("--development", type=Path)
            command.add_argument("--development-sha256")
    for command in commands.choices.values():
        command.add_argument("--allow-final", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.mode == "collect":
            summary = dict(manifest_sha256=collect(args.output, bank=args.bank, family=args.family,
                                                   allow_final=args.allow_final, allow_gpu=args.allow_gpu))
        else:
            manifest, arrays = load_bundle(args.path, expected_sha256=args.expected_sha256, allow_final=args.allow_final)
            if args.mode == "replay":
                summary = replay(manifest, arrays, allow_final=args.allow_final, allow_gpu=args.allow_gpu,
                                 motor_targets=args.motor_targets, hold_ticks=args.hold_ticks,start_stage=args.start_stage)
            else:
                summary = {k: manifest[k] for k in ("bank", "family", "model_sha256", "cases", "split")}
                summary["valid_samples"] = int(arrays["valid"].sum())
                _require(bool(args.development) == bool(args.development_sha256),
                         "Pass both --development and --development-sha256 to check the split")
                if args.development:
                    dev, _ = load_bundle(args.development, expected_sha256=args.development_sha256)
                    check_case_split(manifest, dev)
                    summary["case_disjoint_development"] = True
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
