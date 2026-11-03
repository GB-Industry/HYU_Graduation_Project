"""Preparatory whole-route BC/PPO API; importing this module never imports Torch.

No learning or qualification is performed by import or by the pure helpers.
Real actor/optimizer checks belong to approved, supervised jobs; importing this
module or passing its pure tests is not numerical or physical qualification.

Future runner contract:
* Install worker limits/guards first. Use the new supervised training pool, with
  the pinned proposal below, not any frozen motor-learning account. The runner
  owns the cumulative 160 starts/100000 updates and protected 48 evaluations.
* config.dataset is a list of canonical episode directories. dataset_files maps
  each directory to explicit SHA256s (including REQUIRED_FILES); physical_traincases
  maps each directory to {profile, world, seed, profile_physical, world_physical}.
  split_manifest has profiles/worlds maps of name -> {split, physical}; include
  ALL preregistered train/known/validation/test cases, including physical aliases.
  Pin this entire config in the supervisor request. No validation/test fitting.
* whole_route_gate is {directory, files, physical_traincase}, an independently
  checked successful nonlearning route, not a boolean assertion. Its request must
  pin world_config and direct applied-hand-load coverage as well as the actual
  profile. The first qualified BASE route predates these fields and is NOT an
  admissible training gate/dataset; require fresh, unmodified receipts.
* train_bc(job, budget) additionally requires explicit updates and seed. It never
  starts an environment, queries a teacher, or adds synthetic/noisy examples.
* create_policy(job, budget, normalizer, action_abi) is the scratch initializer.
  PPOContinuation(policy, job, budget) consumes measured transitions only, from
  config.collection_cases (physical_traincases with the same split_manifest).
  Bind each recorded episode to its actual physical_traincase. Record
  the latent and log probability BEFORE decoding/projection. Flush at each normal
  collection boundary; discard_abort on operational/resource failure, never invent
  a terminal reward. Native rollout/reset and their charges remain runner-owned.
* guide_context + decode_request produce rate requests only. The existing owner
  must execute these through motor_knot, preserving all contact/fatigue checks.
  Use the same deterministic guide grip rule for learned/nonlearning comparators;
  never call CommandGuide.action/correct_world_targets for the learned policy.

save/load use CPU state dictionaries, weights_only=True, and an exact SHA256.
The integrating runner must match checkpoint action_abi to its compiled model,
pin request world_config to the actually constructed world, and preserve the
supervisor/source receipts. Never treat this module as a dispatcher/authority.
Training receipts are imitation diagnostics, NOT native policy qualification.
V3 delegates source/preparation to the shared nominal guide. Actual separation
authority gates all 25 offsets; previous_action is retained as provenance but
excluded from learned features. BC fits full-authority/full-window effects only;
all real returns remain value targets. V2 evidence needs its archived source.
"""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .motor_skill import CAPABILITY_FIELDS, OBSERVATION_SHAPES, observation, profile_group
from .schema import ClimberProfile


PROPOSAL_SHA256 = "0ea10120b76175b76b2dbb757a0b403f7efc21eb88e0ed9df82b756d50b736af"
KEYS = tuple(OBSERVATION_SHAPES)
REQUIRED_FILES = frozenset(("request.json", "result.json", "supervisor.json",
                            "source_snapshot.json", "causal_transitions.npz"))
REQUEST_FIELDS = ("id", "kind", "config", "quota", "runtime_cap_s", "fingerprint", "sources", "producer_git",
                  "output", "authorization_sha256", "boot_id", "pool", "envs", "cpus", "artifact_cap_bytes",
                  "file_limit_bytes", "worker_file_limit", "proposal_sha256")
DECODER = dict(version="motor_followup_offset_v3", kind="guide_anchor_plus_actual_profile_offset", offset_rad=.25,
               actor_size=25, native_action_size=26, probability="Gaussian_latent_tanh_before_decoder",
               policy_period_s=.02, reference_rate_rad_s=.5, reference_acceleration_rad_s2=2.,
               phase_authority=dict(goal="argmax_onehot_goal_limb", source_contact_column=0, separated_column=3,
                   timer_column=0, zero_until_s=.1, full_at_s=.3, ramp="C2_quintic", hinges="all25_same_scalar"),
               feature_mask=dict(excluded=["previous_action"], reason="held_rate_effect_equivalence"),
               imitation="full_window_and_authority_one_only; source_prep_not_learned",
               projection="rate_request_then_owner_motor_knot", grip="deterministic_guide_not_learned")
LOGP_REPLAY_TOLERANCE = .002  # Float32 reduction of 25 small-sigma request terms.


def phase_authority(obs):
    """Actual designated-limb separation, never a guide clock or LF-only mask."""
    goal = _real(obs["goal_limb"], (4,), "goal limb")
    state = _real(obs["contact_state"], (4, 4), "actual contact state")
    timers = _real(obs["contact_timers"], (4, 2), "actual contact timers")
    valid = _real(obs["measurement_valid"], (4,), "measurement availability")
    if (not np.isin(goal, (0., 1.)).all() or goal.sum() != 1.
            or not np.isin(state, (0., 1.)).all() or np.any(timers < 0.)
            or not np.isin(valid, (0., 1.)).all()):
        raise ValueError("Invalid actual goal/contact/timer flags")
    limb = int(goal.argmax())
    if valid[limb] != 1.:
        raise ValueError("Designated contact measurement unavailable")
    if state[limb, 0] == 1. or state[limb, 3] != 1.:
        return 0.
    if timers[limb, 0] <= .1 + 1e-7:
        return 0.  # Preserve the native-clock endpoint after float32 observation rounding.
    s = float(np.clip((timers[limb, 0] - .1) / .2, 0., 1.))
    if timers[limb, 0] >= .3 - 1e-7:
        return 1.
    return s ** 3 * (10. - 15. * s + 6. * s * s)


def feature_mask():
    """Request-history equivalence must not create a learned physical dependency."""
    values = {k: np.ones(s) for k, s in OBSERVATION_SHAPES.items()}
    values["previous_action"][...] = 0.
    return flatten(values)


def _real(value, shape, name):
    value = np.asarray(value)
    if value.shape != shape or value.dtype.kind not in "fiu" or not np.isfinite(value).all():
        raise ValueError(f"{name}: require finite real shape {shape}")
    with np.errstate(over="raise", invalid="raise"):
        try:
            return value.astype(np.float64)
        except FloatingPointError as error:
            raise ValueError(name + ": nonfinite conversion") from error


def _flags(value, n, name):
    value = np.asarray(value)
    if value.shape != (n,) or value.dtype.kind not in "bifu" or not np.isin(value, (0, 1)).all():
        raise ValueError(name + ": require literal boolean flags")
    return value.astype(bool)


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(name + ": require explicit integer")
    return value


def _digest(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("Require exact lowercase SHA256")
    return value


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def flatten(obs):
    if set(obs) != set(KEYS):
        raise ValueError("Observation ABI mismatch")
    vector = np.concatenate([_real(obs[k], OBSERVATION_SHAPES[k], k).ravel() for k in KEYS])
    if np.any(np.abs(vector) > np.finfo(np.float32).max):
        raise ValueError("Observations are not representable as finite float32")
    return vector.astype(np.float32)


def physical_scales():
    units = {k: np.ones(s) for k, s in OBSERVATION_SHAPES.items()}
    for key in ("joint_position", "reference_position", "joint_ranges"):
        units[key][...] = math.pi
    units["gravity_body"][...] = 9.81
    units["motor_limits"][...] = 200.
    units["capabilities"][-3:] = (850., .01, .05)
    units["hand_state"][:, :2] = 850.
    units["foot_state"][:, :2] = (800., .01)
    units["contact_timers"][...] = 10.
    units["clocks"][...] = (20., 10., 60.)
    return flatten(units)


@dataclass(frozen=True)
class Normalizer:
    mean: np.ndarray
    scale: np.ndarray
    units: np.ndarray
    feature_mask: np.ndarray

    def __post_init__(self):
        size = sum(math.prod(s) for s in OBSERVATION_SHAPES.values())
        for key in ("mean", "scale", "units", "feature_mask"):
            value = _real(getattr(self, key), (size,), key).astype(np.float32)
            if not np.isfinite(value).all():
                raise ValueError("Nonfinite normalization conversion")
            value.flags.writeable = False
            object.__setattr__(self, key, value)
        if (np.any(self.scale <= 0) or np.any(self.units <= 0)
                or not np.isin(self.feature_mask, (0., 1.)).all()
                or np.any(self.feature_mask[feature_mask() == 0.] != 0.)):
            raise ValueError("Invalid frozen normalization")

    @classmethod
    def fit(cls, training_observations):
        x = np.asarray(training_observations)
        units = physical_scales()
        if x.ndim != 2 or len(x) == 0:
            raise ValueError("Require training-only observation rows")
        x = _real(x, (len(x), len(units)), "training observations") / units
        spread = x.std(0)
        return cls(x.mean(0), np.maximum(spread, .05), units, (spread >= 1e-6) * feature_mask())

    def transform(self, x):
        x = np.asarray(x)
        x = _real(x, x.shape, "observations")
        if x.ndim not in (1, 2) or x.shape[-1] != len(self.mean):
            raise ValueError("Normalizer feature ABI mismatch")
        return (np.clip((x / self.units - self.mean) / self.scale, -10., 10.) * self.feature_mask).astype(np.float32)

    def metadata(self):
        return {k: getattr(self, k).tolist() for k in ("mean", "scale", "units", "feature_mask")}


def full_window_mask(elapsed_s, period_s=.02):
    elapsed = np.asarray(elapsed_s)
    elapsed = _real(elapsed, (len(elapsed),), "actual durations")
    if not np.isfinite(period_s) or period_s <= 0 or np.any(elapsed <= 0) or np.any(elapsed > period_s + 1e-12):
        raise ValueError("Require actual positive durations within the policy window")
    return elapsed >= period_s - 1e-12


def offset_labels(issued_hinges, guide_anchor, profile_offset, elapsed_s, *, authorities=None):
    """Actual next-issued effects, NOT historical actor requests. Keep partial returns."""
    n = len(elapsed_s)
    issued, anchor, offset = (_real(v, (n, 25), k) for v, k in
        ((issued_hinges, "issued hinges"), (guide_anchor, "guide anchor"), (profile_offset, "profile offset")))
    labels = (issued - anchor - offset) / DECODER["offset_rad"]
    mask = full_window_mask(elapsed_s)
    if authorities is not None:
        authority = _real(authorities, (n,), "actual phase authorities")
        if np.any((authority < 0.) | (authority > 1.)):
            raise ValueError("Phase authority outside [0, 1]")
        mask &= authority == 1.  # Never divide by a tiny ramp or fit source prep.
    if np.any(np.abs(labels[mask]) > 1.):
        maximum = float(np.abs(issued[mask] - anchor[mask] - offset[mask]).max())
        raise ValueError(f"Full-window observed effects exceed decoder: {maximum!r} rad > {DECODER['offset_rad']!r} rad")
    if not np.isfinite(labels).all() or np.any(np.abs(labels) > np.finfo(np.float32).max):
        raise ValueError("Nonfinite/unrepresentable effect labels")
    return labels.astype(np.float32), mask


def elapsed_segments(elapsed_s, episode_ids, block_s):
    """Diagnostic blocks by real elapsed time, reset only at episode boundaries."""
    full_window_mask(elapsed_s)
    ids = np.asarray(episode_ids)
    if ids.shape != (len(elapsed_s),) or not math.isfinite(block_s) or block_s <= 0:
        raise ValueError("Invalid episode/time segmentation")
    result, elapsed, prior = [], 0., None
    for episode, duration in zip(ids, elapsed_s):
        if episode != prior:
            elapsed = 0.
        result.append(math.floor((elapsed + 1e-12) / block_s))
        elapsed += duration
        prior = episode
    return np.asarray(result, dtype=np.int64)


def duration_gae(rewards, values, next_values, elapsed_s, terminated, truncated, episode_ids, *, lam=.98):
    """Time-aware gamma/lambda; truncation bootstraps but cannot carry across reset."""
    n = len(rewards)
    rewards, values, next_values = (_real(v, (n,), k) for v, k in
        ((rewards, "rewards"), (values, "values"), (next_values, "next values")))
    full_window_mask(elapsed_s)
    if len(elapsed_s) != n or not math.isfinite(lam) or not 0 <= lam <= 1:
        raise ValueError("Invalid GAE durations/lambda")
    terminal, truncation = _flags(terminated, n, "terminated"), _flags(truncated, n, "truncated")
    ids = np.asarray(episode_ids)
    if ids.shape != (n,) or ids.dtype.kind not in "iu" or np.any(ids < 0) or np.any(terminal & truncation):
        raise ValueError("Invalid episode/terminal ABI")
    seen = set()
    for i in range(n):
        if i == 0 or ids[i] != ids[i - 1]:
            if int(ids[i]) in seen or i and not (terminal[i - 1] or truncation[i - 1]):
                raise ValueError("Episode reset without a real boundary, or repeated episode")
            seen.add(int(ids[i]))
        elif terminal[i - 1] or truncation[i - 1]:
            raise ValueError("Transition after episode end requires a new episode ID")
    fraction = np.asarray(elapsed_s, dtype=float) / .02
    discounts, traces = .999 ** fraction, lam ** fraction
    advantage, carry = np.empty(n), 0.
    with np.errstate(over="raise", invalid="raise"):
        for i in range(n - 1, -1, -1):
            continuation = i + 1 < n and ids[i] == ids[i + 1] and not (terminal[i] or truncation[i])
            delta = rewards[i] + discounts[i] * (0. if terminal[i] else next_values[i]) - values[i]
            carry = delta + (discounts[i] * traces[i] * carry if continuation else 0.)
            advantage[i] = carry
        returns = advantage + values
    if not np.isfinite(advantage).all() or not np.isfinite(returns).all():
        raise ValueError("Nonfinite duration-aware GAE")
    return advantage, returns


def tanh_gaussian_log_prob(latent, mean, log_std):
    """NumPy identity for the request density, before any deterministic decoder."""
    z = np.asarray(latent)
    if z.ndim not in (1, 2) or z.shape[-1] != 25:
        raise ValueError("Require 25-dimensional latents")
    z, mean = _real(z, z.shape, "latent"), _real(mean, z.shape, "mean")
    log_std = _real(log_std, (25,), "log std")
    correction = 2. * (math.log(2.) - z - np.logaddexp(0., -2. * z))
    with np.errstate(over="raise", invalid="raise"):
        result = (-.5 * ((z - mean) / np.exp(log_std)) ** 2 - log_std - .5 * math.log(2. * math.pi) - correction).sum(-1)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite request density")
    return result


def guide_context(env, guide):
    """Nominal prerecorded anchor and source offset; no seam/Jacobian correction.

    The grip rule is identical to CommandGuide.action's deterministic rule. Future
    matched comparators must use this helper too; the frozen teacher is unchanged.
    """
    time = guide.time(env, env.spec.policy_period_s)
    offset = guide._source_offset
    if offset is None:
        raise ValueError("Guide must be bound to the actual source before decoding")
    grip = 0.
    if env.goal is not None and env.goal[0].is_hand:
        release = guide.releases[min(env._move_index, env._task_moves - 1)]
        if release is not None and guide.time(env) >= release:
            grip = 1. if env._released else -1.
    return dict(guide_anchor=_real(guide.sample(guide.positions, time), (25,), "guide anchor"),
                profile_offset=_real(offset, (25,), "profile source offset"), grip_request=grip)


def decode_request(obs, request, guide_anchor, profile_offset, *, grip_request, dt, steps):
    """Return actions26. Only the native owner may commit motor_knot references."""
    from .motor_teacher import rate_request
    request = _real(request, (25,), "bounded actor request")
    if np.any(np.abs(request) > 1.) or type(grip_request) not in (int, float) or grip_request not in (-1., 0., 1.):
        raise ValueError("Invalid actor request or deterministic grip")
    target = (_real(guide_anchor, (25,), "guide anchor") + _real(profile_offset, (25,), "profile offset")
              + DECODER["offset_rad"] * phase_authority(obs) * request)
    action = rate_request(obs["reference_position"], obs["reference_velocity"], target, dt=dt, steps=steps)
    action[-1] = grip_request
    return action.astype(np.float32)


def _physical_group(physical, kind):
    if kind == "profiles":
        return profile_group(ClimberProfile(**physical))
    if not isinstance(physical, dict) or set(physical) != {
            "hand_target_delta_xyz_m", "foot_target_delta_xyz_m", "foot_friction", "hand_quality"}:
        raise ValueError("Require complete physical world config")
    for k in ("hand_target_delta_xyz_m", "foot_target_delta_xyz_m"):
        _real(physical[k], (3,), k)
    for k in ("foot_friction", "hand_quality"):
        if type(physical[k]) not in (int, float) or not math.isfinite(physical[k]) or physical[k] <= 0:
            raise ValueError("Require positive physical world contact parameters")
    # Normalize numeric JSON aliases such as 0 and 0.0, not just case names.
    def canonical(value):
        if isinstance(value, dict):
            return {k: canonical(v) for k, v in value.items()}
        if isinstance(value, list):
            return [canonical(v) for v in value]
        if type(value) in (int, float) and math.isfinite(value):
            return float(value) if value else 0.
        raise ValueError("World config requires finite numeric physical fields")
    return json.dumps(canonical(physical), sort_keys=True, separators=(",", ":"), allow_nan=False)


def validate_fit_cases(cases, split_manifest):
    """Reject physical aliases of holdouts independently for profiles AND worlds."""
    allowed = {}
    for kind in ("profiles", "worlds"):
        bank = split_manifest.get(kind)
        if not isinstance(bank, dict) or not bank:
            raise ValueError("Require full physical split manifest: " + kind)
        groups, holdouts = {}, set()
        for name, row in bank.items():
            if row.get("split") not in ("train", "known", "validation", "test"):
                raise ValueError("Unknown physical split")
            group = _physical_group(row["physical"], kind)
            groups[name] = group
            if row["split"] in ("validation", "test") or name.startswith(("validation_", "test_")):
                holdouts.add(group)
        allowed[kind] = {name: group for name, group in groups.items()
                         if bank[name]["split"] in ("train", "known") and group not in holdouts}
    for case in cases:
        _integer(case["seed"], "episode seed")
        if case["seed"] >= 2 ** 32:
            raise ValueError("Invalid seed")
        for kind, key in (("profiles", "profile"), ("worlds", "world")):
            group = _physical_group(case[key + "_physical"], kind)
            if allowed[kind].get(case[key]) != group:
                raise ValueError("Fitting forbidden for heldout/unknown physical " + key)


def _read_bundle(directory, files):
    directory = Path(directory).absolute()
    if directory != directory.resolve() or not directory.is_dir() or not REQUIRED_FILES <= set(files):
        raise ValueError("Require canonical episode directory and complete explicit file hashes")
    payload = {}
    for name, digest in files.items():
        path = directory / name
        if Path(name).name != name or path.is_symlink() or not path.is_file():
            raise ValueError("Require flat canonical evidence files")
        # Parse exactly the bytes whose digest was checked, not a second read.
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != _digest(digest):
            raise ValueError("Episode file identity changed: " + name)
        payload[name] = raw
    return directory, payload


def _episode(directory, files, case, *, teacher=True):
    """Read-only receipt/row validation. Success bits alone are insufficient."""
    import io
    directory, payload = _read_bundle(directory, files)
    request, result, supervisor, snapshot = [json.loads(payload[name]) for name in
        ("request.json", "result.json", "supervisor.json", "source_snapshot.json")]
    config = request["config"]
    if (request.get("id") != directory.name or request.get("output") != str(directory)
            or request.get("kind") not in (("teacher",) if teacher else ("teacher", "native"))
            or not request.get("producer_git") or not request.get("sources")
            or request.get("proposal_sha256") != PROPOSAL_SHA256
            or config.get("mode") != "route" or config.get("world_config") != case["world_physical"]
            or any(config.get(k) != case[k] for k in ("profile", "world", "seed"))):
        raise ValueError("Request/physical traincase/provenance mismatch")
    for digest in request["sources"].values():
        _digest(digest)
    if snapshot != dict(producer_git=request["producer_git"], sources=request["sources"], guide_files=config.get("guide_files", {})):
        raise ValueError("Source snapshot mismatch")
    if not config.get("guide_files") or any(not _digest(d) for d in config["guide_files"].values()):
        raise ValueError("Missing pinned guide provenance")
    if (any(k not in request or supervisor.get(k) != request[k] for k in REQUEST_FIELDS) or supervisor.get("state") != "succeeded"
            or supervisor.get("actual_complete") is not True or supervisor.get("details", {}).get("returncode") != 0
            or supervisor["details"].get("hard_limit") or supervisor["details"].get("reason")
            or supervisor["details"].get("files", {}).get("result.json") != files["result.json"]):
        raise ValueError("Supervisor does not bind a successful completed request/result")
    info = result.get("final_info", {})
    if (any(result.get(k) is not True for k in ("complete", "physical_success", "climb_success", "sources_unchanged"))
            or result.get("mode") != "route" or result.get("error") or result.get("problems")
            or result.get("training") is not False or result.get("native_state_adoption") is not False
            or result.get("producer_git") != request["producer_git"] or result.get("world") != case["world"]
            or any(info.get(k) is not True for k in ("climb_success", "observation_valid", "fatigue_accounting_valid"))
            or info.get("readiness", {}).get("ready") is not True
            or not math.isfinite(info.get("readiness", {}).get("duration", float("nan")))
            or info["readiness"]["duration"] < .5 - 1e-12):
        raise ValueError("Negative, incomplete, counterfactual or unavailable route evidence")
    actual_profile = ClimberProfile(**result["profile"])
    if profile_group(actual_profile) != _physical_group(case["profile_physical"], "profiles"):
        raise ValueError("Actual physical profile mismatch")
    base = ClimberProfile("baseline")
    scales = config.get("profile_scales", {})
    if any(getattr(actual_profile, k) != getattr(base, k) * scales.get(k, 1.) for k in CAPABILITY_FIELDS):
        raise ValueError("Requested profile transform differs from actual profile")
    if config.get("world") != "train_nominal" and result.get("world_variation_implemented") is not True:
        raise ValueError("Requested world variation was not implemented")
    goals = [(e.get("limb"), e.get("target")) for e in result.get("events", []) if e.get("event") == "MOVE_READY"]
    final = result.get("final_measurement", {})
    if (len(goals) != 4 or len({g[0] for g in goals}) != 4 or info.get("completed_moves") != 4
            or final.get("contacts_valid") is not True or final.get("contacts") != dict(goals)
            or not math.isfinite(result.get("actual_pelvis_rise_m", float("nan"))) or result["actual_pelvis_rise_m"] < .08):
        raise ValueError("Missing measured whole-route completion")
    dt = config.get("dt")
    if dt not in (.001, .002) or isinstance(dt, bool):
        raise ValueError("Invalid native clock")
    metrics, quality = result.get("physical_metrics", {}), result.get("quality", {})
    if metrics.get("available") is not True or metrics.get("errors") or quality.get("available") is not True or quality.get("timestep_s") != dt:
        raise ValueError("Missing native/quality measurements")
    model = metrics.get("model", {})
    limits = _real(model.get("motor_limits_Nm"), (25,), "physical motor limits")
    ranges = _real(model.get("limits_rad"), (25, 2), "physical joint ranges")
    if np.any(limits <= 0) or np.any(ranges[:, 0] >= ranges[:, 1]):
        raise ValueError("Invalid physical ROM/torque limits")
    native = 0
    for phase in ("source", "actions"):
        m, q = metrics.get(phase, {}), quality.get(phase, {})
        n = _integer(m.get("native_intervals"), "native intervals", 1)
        native += n
        if (m.get("finite_samples") != n or m.get("compiled_limits_changed") is not False
                or q.get("native_intervals") != n or q.get("fatigue_updates") != n
                or q.get("counts", {}).get("observed_unavailable_intervals") != 0
                or not math.isclose(m["end_time_s"] - m["start_time_s"], n * dt, rel_tol=0., abs_tol=1e-9)):
            raise ValueError("Incomplete native/fatigue/clock coverage")
        if _integer(q.get("counts", {}).get("applied_hand_load_checked_intervals"), "direct applied hand load count") != n:
            raise ValueError(phase + ": incomplete direct applied hand load coverage")
        for field, cap in dict(unavailable_intervals=0, clock_errors=0, warning_count_max=0,
                external_force_max_abs=0, root_actuation_max_abs=0, motor_violation_max_Nm=1e-8,
                rom_violation_max_rad=1e-8, root_linear_speed_max_m_s=.1,
                root_angular_speed_max_rad_s=.5, hinge_speed_max_rad_s=1.).items():
            v = m.get(field, float("nan"))
            if not math.isfinite(v) or not 0 <= v <= cap:
                raise ValueError("Invalid actual native metric: " + field)
        for epoch in ("applied", "endpoint"):
            contacts = q.get("contacts", {}).get(epoch, {})
            sampled = _integer(contacts.get("sampled_intervals"), "actual foot query coverage")
            if sampled > n or (epoch == "endpoint" or phase == "actions") and sampled != n:
                raise ValueError("Missing actual applied/endpoint foot coverage")
            for key in ("required_stance_valid", "feet_measurement_valid"):
                if contacts.get(key + "_fraction") != (1. if sampled else None):
                    raise ValueError("Invalid measured foot coverage/fraction")
            # Applied hand loads are checked directly above, not inferred from
            # the live FOOT-query bucket (whose hand fraction may be null).
            if epoch == "endpoint" and contacts.get("attached_hands_valid_fraction") != 1.:
                raise ValueError("Missing actual endpoint attached hand coverage")
        for field in ("hinge_velocity_rad_s", "fd_acceleration_rad_s2", "applied_torque_Nm",
                      "applied_native_qacc_rad_s2", "work_absolute_J", "work_positive_J", "work_negative_J",
                      "requested_torque_Nm", "commanded_torque_Nm", "command_limits_Nm", "requested_clipped",
                      "applied_at_limit", "fd_jerk_rad_s3", "torque_variation_Nm", "torque_rate_Nm_s"):
            sample = q.get("metrics", {}).get(field, {})
            expected = n - int(phase == "source" and field in ("fd_jerk_rad_s3", "torque_variation_Nm", "torque_rate_Nm_s"))
            if sample.get("samples") != expected or np.any(_real(sample.get("max_abs"), (25,), field) < 0):
                raise ValueError("Missing native per-joint quality coverage")
        for bound in ("min", "max"):
            if not np.array_equal(q["metrics"]["command_limits_Nm"].get(bound), limits):
                raise ValueError("Actual commanded torque limits changed")
    counts = result.get("actual_resources", {})
    if (any(result.get(k) != native for k in ("native_steps", "fatigue_updates", "recorder_steps"))
            or counts.get("native_intervals") != native or counts.get("episodes") != 1
            or counts.get("optimizer_updates") != 0 or supervisor.get("actual") != counts
            or not math.isclose(metrics["source"]["end_time_s"], metrics["actions"]["start_time_s"], rel_tol=0., abs_tol=1e-9)):
        raise ValueError("Actual execution counters mismatch")
    qi = np.asarray(model.get("qpos_indices"))
    names = model.get("joint_names", [])
    if (qi.shape != (25,) or qi.dtype.kind not in "iu" or set(qi.tolist()) != set(range(7, 32))
            or len(names) != 25 or len(set(names)) != 25 or quality.get("actuator_joints") != names
            or model.get("root_actuator_count") != 0 or model.get("timestep_s") != dt):
        raise ValueError("Invalid all-25 motor ABI")
    abi = dict(joint_names=names, qpos_indices=qi.tolist(), qvel_indices=(qi - 1).tolist(), actor_size=25, native_size=26)
    with np.load(io.BytesIO(payload["causal_transitions.npz"]), allow_pickle=False) as archive:
        arrays = {k: archive[k].copy() for k in archive.files}
    required = {p + k for p in ("obs__", "next__") for k in KEYS} | {
        "actions", "rewards", "terminated", "truncated", "elapsed_s", "move_id", "next_move_id",
        "preaction_time_s", "issued_q_ref", "issued_qd_ref", "guide_time_s", "guide_anchor", "profile_offset"}
    if set(arrays) != required:
        raise ValueError("Incomplete/extra causal transition fields; model queries must be separate")
    n = len(arrays["rewards"])
    if n == 0 or result.get("causal_transition_count") != n or counts.get("policy_decisions") != n or len(result.get("decisions", [])) != n:
        raise ValueError("Incomplete causal rows")
    for prefix in ("obs__", "next__"):
        for k in KEYS:
            _real(arrays[prefix + k], (n, *OBSERVATION_SHAPES[k]), prefix + k)
        for i in range(n):
            observation({k: arrays[prefix + k][i] for k in KEYS})
        if not np.all(arrays[prefix + "measurement_valid"] == 1.):
            raise ValueError("Unavailable observation measurements")
        capabilities = np.array([getattr(actual_profile, k) for k in CAPABILITY_FIELDS], dtype=np.float32)
        if (not np.all(arrays[prefix + "capabilities"] == capabilities)
                or not np.allclose(arrays[prefix + "motor_limits"], limits, rtol=0., atol=2e-5)
                or not np.allclose(arrays[prefix + "joint_ranges"], ranges, rtol=0., atol=2e-7)):
            raise ValueError("Observation physical profile/model differs from traincase")
    shapes = dict(actions=(n, 26), rewards=(n,), elapsed_s=(n,), preaction_time_s=(n,),
                  issued_q_ref=(n, 32), issued_qd_ref=(n, 31), guide_time_s=(n,), guide_anchor=(n, 25), profile_offset=(n, 25))
    for k, shape in shapes.items():
        arrays[k] = _real(arrays[k], shape, k)
    terminal, truncated = (_flags(arrays[k], n, k) for k in ("terminated", "truncated"))
    if not terminal[-1] or terminal[:-1].any() or truncated.any() or np.any(np.abs(arrays["actions"]) > 1.):
        raise ValueError("Require one real successful complete episode per directory")
    full_window_mask(arrays["elapsed_s"])
    ticks = arrays["elapsed_s"] / dt
    times = arrays["preaction_time_s"]
    if (not np.allclose(ticks, np.rint(ticks), rtol=0., atol=1e-8)
            or not np.allclose(times[1:], times[:-1] + arrays["elapsed_s"][:-1], rtol=0., atol=1e-9)
            or not math.isclose(times[0], metrics["actions"]["start_time_s"], abs_tol=1e-9, rel_tol=0.)
            or not math.isclose(times[-1] + arrays["elapsed_s"][-1], metrics["actions"]["end_time_s"], abs_tol=1e-9, rel_tol=0.)):
        raise ValueError("Noncausal or invented native elapsed time")
    for k in ("move_id", "next_move_id"):
        if arrays[k].shape != (n,) or arrays[k].dtype.kind not in "iu" or np.any(arrays[k] < 0):
            raise ValueError("Invalid actual move IDs")
    if (arrays["move_id"][0] != 0 or arrays["next_move_id"][-1] != 4
            or not np.array_equal(arrays["next_move_id"][:-1], arrays["move_id"][1:])
            or np.any(arrays["next_move_id"] < arrays["move_id"])
            or np.any(arrays["next_move_id"] > arrays["move_id"] + 1)):
        raise ValueError("Broken move continuity")
    if not np.allclose(arrays["profile_offset"], arrays["profile_offset"][0], rtol=0., atol=1e-12):
        raise ValueError("Profile source offset changed inside an episode")
    for k in KEYS:
        if not np.array_equal(arrays["next__" + k][:-1], arrays["obs__" + k][1:]):
            raise ValueError("Broken causal observation continuity")
    if (not np.allclose(arrays["next__reference_position"], arrays["issued_q_ref"][:, qi], rtol=0., atol=2e-7)
            or not np.allclose(arrays["next__reference_velocity"], arrays["issued_qd_ref"][:, qi - 1], rtol=0., atol=2e-7)):
        raise ValueError("Issued references differ from actual next observation")
    for i, row in enumerate(result["decisions"]):
        actual = row.get("info", {})
        if (row.get("causal_transition_retained") is not True or row.get("index") != i
                or row.get("move_id") != arrays["move_id"][i] or row.get("reward") != arrays["rewards"][i]
                or any(actual.get(k) is not True for k in ("observation_valid", "reward_measurement_valid", "fatigue_accounting_valid"))
                or actual.get("physical_failure") or actual.get("error")
                or any(not np.array_equal(np.asarray(actual.get(k)), arrays[a][i]) for k, a in
                       (("requested_action", "actions"), ("issued_q_ref", "issued_q_ref"), ("issued_qd_ref", "issued_qd_ref"), ("elapsed_s", "elapsed_s")))
                or any(not np.array_equal(np.asarray(row.get("guide_context", {}).get(k)), arrays[k][i]) for k in
                       ("guide_time_s", "guide_anchor", "profile_offset"))):
            raise ValueError("Causal row is not an actual measured teacher command")
    x = np.stack([flatten({k: arrays["obs__" + k][i] for k in KEYS}) for i in range(n)])
    authority = np.array([phase_authority({k: arrays["obs__" + k][i] for k in KEYS}) for i in range(n)])
    labels, imitation = (offset_labels(arrays["issued_q_ref"][:, qi], arrays["guide_anchor"], arrays["profile_offset"], arrays["elapsed_s"], authorities=authority)
                         if teacher else (None, None))
    return dict(x=x, labels=labels, imitation=imitation, authority=authority, arrays=arrays, action_abi=abi,
                provenance=dict(directory=str(directory), files=files, physical_traincase=case, producer_git=request["producer_git"]))


def load_dataset(config):
    """Pure offline fitting inputs. No native replay, actors, or holdout statistics."""
    directories = config["dataset"]
    if not isinstance(directories, list) or not directories or len(set(directories)) != len(directories):
        raise ValueError("dataset must list distinct episode directories")
    cases = [config["physical_traincases"][p] for p in directories]
    validate_fit_cases(cases, config["split_manifest"])
    episodes = [_episode(p, config["dataset_files"][p], case) for p, case in zip(directories, cases)]
    abi = episodes[0]["action_abi"]
    if any(e["action_abi"] != abi for e in episodes):
        raise ValueError("Episode action ABIs differ")
    result = {k: np.concatenate([e[k] for e in episodes]) for k in ("x", "labels", "imitation", "authority")}
    result["arrays"] = {k: np.concatenate([e["arrays"][k] for e in episodes]) for k in episodes[0]["arrays"]}
    result.update(episode_ids=np.concatenate([np.full(len(e["x"]), i, dtype=np.int64) for i, e in enumerate(episodes)]),
                  provenance=[e["provenance"] for e in episodes], action_abi=abi)
    if not result["imitation"].any():
        raise ValueError("No full-window/full-authority rows for imitation")
    return result


def _approved_job(job, budget):
    """Fail before Torch/model construction. This is not a substitute for dispatch."""
    if (job.get("proposal_sha256") != PROPOSAL_SHA256 or job.get("pool") != "training"
            or job.get("kind") != "training" or job.get("config", {}).get("algorithm") not in ("bc", "ppo")
            or getattr(budget, "job", None) != job
            or not callable(getattr(budget, "charge", None))):
        raise ValueError("Require an approved follow-up training job and its WorkerBudget")
    supervisor = budget.supervisor
    rules = supervisor.rules
    if (rules.get("unit_test_only") or rules.get("proposal_sha256") != PROPOSAL_SHA256
            or rules.get("native_episode_starts") != 160 or rules.get("optimizer_updates") != 100000
            or rules.get("evaluation_escrow", {}).get("episodes") != 48
            or rules.get("learner_gpu_authorized") is not False):
        raise ValueError("Wrong resource authority or evaluation escrow")
    live = supervisor.get(job["id"])
    if (live.get("state") != "running" or live.get("actual_complete")
            or any(k not in job or live.get(k) != job[k] for k in REQUEST_FIELDS)):
        raise ValueError("Training reservation is not live and request-bound")
    seed = _integer(job["config"]["seed"], "model seed")
    if seed >= 2 ** 32:
        raise ValueError("Invalid model seed")
    gate = job["config"].get("whole_route_gate")
    if not isinstance(gate, dict) or not {"directory", "files", "physical_traincase"} <= set(gate):
        raise ValueError("Missing pinned whole-route qualification evidence")
    _episode(gate["directory"], gate["files"], gate["physical_traincase"], teacher=False)
    if job["config"]["algorithm"] == "ppo":
        cases = job["config"]["collection_cases"]
        if not isinstance(cases, list) or not cases:
            raise ValueError("Require explicit PPO collection physical traincases")
        validate_fit_cases(cases, job["config"]["split_manifest"])


def _action_abi(abi):
    if not isinstance(abi, dict) or set(abi) != {"joint_names", "qpos_indices", "qvel_indices", "actor_size", "native_size"}:
        raise ValueError("Incomplete checkpoint action ABI")
    qi = np.asarray(abi["qpos_indices"])
    names = abi["joint_names"]
    if (abi["actor_size"] != 25 or abi["native_size"] != 26 or len(names) != 25
            or any(not isinstance(n, str) or not n for n in names) or len(set(names)) != 25
            or qi.shape != (25,) or qi.dtype.kind not in "iu" or set(qi.tolist()) != set(range(7, 32))
            or not np.array_equal(abi["qvel_indices"], qi - 1)):
        raise ValueError("Incompatible checkpoint action ABI")
    return json.loads(json.dumps(abi, allow_nan=False))


def _policy_type():
    import torch
    from torch import nn
    from torch.distributions import Normal

    class RoutePolicy(nn.Module):
        def __init__(self, normalizer, action_abi):
            super().__init__()
            self.action_abi = _action_abi(action_abi)
            for key, value in normalizer.metadata().items():
                self.register_buffer(key, torch.tensor(value, dtype=torch.float32, device="cpu"))
            width = len(normalizer.mean)
            self.actor = nn.Sequential(nn.Linear(width, 64, device="cpu"), nn.Tanh(), nn.Linear(64, 64, device="cpu"),
                                       nn.Tanh(), nn.Linear(64, 25, device="cpu"))
            self.critic = nn.Sequential(nn.Linear(width, 64, device="cpu"), nn.Tanh(), nn.Linear(64, 64, device="cpu"),
                                         nn.Tanh(), nn.Linear(64, 1, device="cpu"))
            nn.init.zeros_(self.actor[-1].weight)
            nn.init.zeros_(self.actor[-1].bias)
            self.log_std = nn.Parameter(torch.full((25,), math.log(.005), device="cpu"))

        def features(self, x):
            if x.device.type != "cpu" or not torch.isfinite(x).all():
                raise ValueError("Require finite CPU policy input")
            return ((x / self.units - self.mean) / self.scale).clamp(-10., 10.) * self.feature_mask

        def distribution(self, x):
            return Normal(self.actor(self.features(x)), self.log_std.clamp(-6., 0.).exp())

        def value(self, x):
            return self.critic(self.features(x)).squeeze(-1)

        def log_prob(self, x, latent):
            correction = 2. * (math.log(2.) - latent - torch.nn.functional.softplus(-2. * latent))
            return (self.distribution(x).log_prob(latent) - correction).sum(-1)

        @torch.no_grad()
        def request(self, obs, *, sample=False):
            x = torch.from_numpy(flatten(obs))[None]
            distribution = self.distribution(x)
            z = distribution.sample() if sample else distribution.mean
            logp, value = self.log_prob(x, z), self.value(x)
            if not all(torch.isfinite(v).all() for v in (z, logp, value)):
                raise ValueError("Nonfinite actor/critic output")
            return z.tanh()[0].numpy().copy(), z[0].numpy().copy(), float(logp[0]), float(value[0])

    return RoutePolicy


def create_policy(job, budget, normalizer, action_abi):
    _approved_job(job, budget)
    import torch
    from scripts.followup_budget import configure_torch
    configure_torch(torch)
    torch.manual_seed(job["config"]["seed"])
    return _policy_type()(normalizer, action_abi).cpu()


class CPUAdam:
    """Fresh CPU Adam moments only; no torch.optim/Dynamo, files, or resume state.

    This lazy real-Torch path is intentionally untested until a budgeted job.
    The caller must charge immediately before step(), including failed attempts.
    """
    def __init__(self, parameters, lr=3e-4):
        import torch
        parameters = list(parameters)
        self.groups = parameters if parameters and isinstance(parameters[0], dict) else [dict(params=parameters, lr=lr)]
        self.state = {}
        for group in self.groups:
            group["params"] = list(group["params"])
            group.setdefault("lr", lr)
            if not math.isfinite(group["lr"]) or group["lr"] <= 0:
                raise ValueError("Require positive Adam learning rate")
            for p in group["params"]:
                if p.device.type != "cpu" or p.dtype != torch.float32 or not torch.isfinite(p).all():
                    raise ValueError("Adam requires finite float32 CPU parameters")

    def zero_grad(self, set_to_none=True):
        if set_to_none is not True:
            raise ValueError("Use explicit set_to_none gradients")
        for group in self.groups:
            for p in group["params"]:
                p.grad = None

    def step(self):
        import torch
        with torch.no_grad():
            for group in self.groups:
                for p in group["params"]:
                    grad = p.grad
                    if grad is None:
                        continue
                    if grad.device.type != "cpu" or grad.is_sparse or not torch.isfinite(grad).all():
                        raise ValueError("Adam requires finite dense CPU gradients")
                    if p not in self.state:
                        self.state[p] = [torch.zeros_like(p), torch.zeros_like(p), 0]
                    mean, variance, step = self.state[p]
                    step += 1
                    self.state[p][2] = step
                    mean.mul_(.9).add_(grad, alpha=.1)
                    variance.mul_(.999).addcmul_(grad, grad, value=.001)
                    denominator = variance.sqrt().div_(math.sqrt(1. - .999 ** step)).add_(1e-8)
                    p.addcdiv_(mean, denominator, value=-group["lr"] / (1. - .9 ** step))


def _step(torch, policy, optimizer, loss, budget, clip):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    if not torch.isfinite(loss) or any(p.grad is not None and not torch.isfinite(p.grad).all() for p in policy.parameters()):
        raise ValueError("Nonfinite loss/gradients")
    torch.nn.utils.clip_grad_norm_(policy.parameters(), clip, error_if_nonfinite=True)
    budget.charge("optimizer_updates")
    optimizer.step()
    if any(not torch.isfinite(p).all() for p in policy.parameters()):
        raise ValueError("Nonfinite updated policy")


def save(path, policy, metadata):
    import torch
    if any(p.device.type != "cpu" or not torch.isfinite(p).all() for p in policy.state_dict().values()):
        raise ValueError("Require finite CPU checkpoint")
    normalizer = Normalizer(**{k: getattr(policy, k).detach().numpy() for k in ("mean", "scale", "units", "feature_mask")})
    metadata = dict(metadata, normalization=normalizer.metadata(), action_abi=policy.action_abi,
                    decoder=DECODER.copy(), observation_abi={k: list(s) for k, s in OBSERVATION_SHAPES.items()})
    _integer(metadata["seed"], "checkpoint seed")
    json.dumps(metadata, allow_nan=False)
    with Path(path).open("xb") as stream:
        torch.save(dict(format_version="motor_followup_policy_v1", state_dict=policy.state_dict(), metadata=metadata), stream)
    return file_sha(path)


def load(path, expected_sha):
    _digest(expected_sha)
    with Path(path).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_sha:
            raise ValueError("Checkpoint identity changed")
        stream.seek(0)
        import torch
        payload = torch.load(stream, map_location="cpu", weights_only=True)
    metadata = payload["metadata"]
    if (payload.get("format_version") != "motor_followup_policy_v1" or metadata.get("decoder") != DECODER
            or metadata.get("observation_abi") != {k: list(s) for k, s in OBSERVATION_SHAPES.items()}):
        raise ValueError("Checkpoint decoder/observation ABI mismatch")
    _integer(metadata["seed"], "checkpoint seed")
    normalizer = Normalizer(**metadata["normalization"])
    policy = _policy_type()(normalizer, metadata["action_abi"]).cpu()
    policy.load_state_dict(payload["state_dict"], strict=True)
    for k, v in normalizer.metadata().items():
        if not torch.equal(getattr(policy, k), torch.tensor(v, dtype=torch.float32, device="cpu")):
            raise ValueError("Checkpoint normalization metadata/state mismatch")
    if any(not torch.isfinite(v).all() for v in policy.state_dict().values()):
        raise ValueError("Nonfinite checkpoint weights")
    return policy.eval(), metadata


def train_bc(job, budget):
    """Future offline CPU job only. No native success is inferred from imitation."""
    config = job["config"]
    if job.get("kind") != "training" or config.get("algorithm") != "bc":
        raise ValueError("BC requires a BC reservation")
    updates = _integer(config["updates"], "BC updates", 1)
    if any(config.get(k, 0) != 0 for k in ("reference_augmentation", "noise_augmentation", "model_queries")):
        raise ValueError("Pure causal BC only; model-query labels require a separate dataset/API")
    _approved_job(job, budget)
    before = budget.actual["optimizer_updates"]
    if updates > job["quota"]["optimizer_updates"] - before:
        raise ValueError("Insufficient optimizer reservation")
    data = load_dataset(config)
    normalizer = Normalizer.fit(data["x"])
    policy = create_policy(job, budget, normalizer, data["action_abi"])
    import torch
    arrays = data["arrays"]
    _, returns = duration_gae(arrays["rewards"], np.zeros(len(data["x"])), np.zeros(len(data["x"])),
        arrays["elapsed_s"], arrays["terminated"], arrays["truncated"], data["episode_ids"], lam=1.)
    # Censored effects remain in the evidence, but cannot influence actor loss.
    fit_labels = np.where(data["imitation"][:, None], data["labels"], 0.)
    x, labels, target = (torch.tensor(v, dtype=torch.float32, device="cpu") for v in (data["x"], fit_labels, returns))
    mask = torch.tensor(data["imitation"], dtype=torch.float32, device="cpu")
    optimizer = CPUAdam(policy.parameters(), lr=3e-4)
    rng, history = np.random.default_rng(config["seed"]), []
    with torch.no_grad():
        initial = float((((policy.distribution(x).mean.tanh() - labels) ** 2).mean(-1) * mask).sum() / mask.sum())
    for update in range(updates):
        idx = torch.tensor(rng.choice(len(x), size=min(128, len(x)), replace=False), device="cpu")
        value_loss = (policy.value(x[idx]) - target[idx]).square().mean()
        active = idx[mask[idx].bool()]
        actor_loss = None if not len(active) else (policy.distribution(x[active]).mean.tanh() - labels[active]).square().mean()
        loss = .1 * value_loss if actor_loss is None else actor_loss + .1 * value_loss
        _step(torch, policy, optimizer, loss, budget, 1.)
        if (update + 1) % 1000 == 0 and update + 1 < updates:
            save(Path(job["output"]) / f"partial-policy-{update + 1:05d}.pt", policy,
                dict(seed=config["seed"], training="causal_route_BC_partial", complete=False,
                    native_qualified=False, full_training_resume_checkpoint=False, optimizer_state_saved=False,
                    optimizer_calls_completed=budget.actual["optimizer_updates"] - before,
                    producer_git=job["producer_git"], proposal_sha256=PROPOSAL_SHA256,
                    scope="Provisional weights for failure analysis only; not a completed training receipt or qualified policy"))
        if update % 100 == 0 or update + 1 == updates:
            history.append(dict(update=update + 1, imitation_mse=None if actor_loss is None else float(actor_loss.detach()), value_mse=float(value_loss.detach())))
    with torch.no_grad():
        prediction, value = policy.distribution(x).mean.tanh(), policy.value(x)
        if not torch.isfinite(prediction).all() or not torch.isfinite(value).all():
            raise ValueError("Nonfinite BC output")
        final = float((((prediction - labels) ** 2).mean(-1) * mask).sum() / mask.sum())
    metadata = dict(seed=config["seed"], training="causal_route_BC", proposal_sha256=PROPOSAL_SHA256,
        producer_git=job["producer_git"], sources=job["sources"], whole_route_gate=config["whole_route_gate"],
        split_manifest=config["split_manifest"],
        dataset=data["provenance"], optimizer_updates=budget.actual["optimizer_updates"] - before,
        partial_windows_excluded_from_imitation=int((~full_window_mask(arrays["elapsed_s"])).sum()),
        source_or_ramp_rows_excluded_from_imitation=int((data["authority"] < 1.).sum()),
        full_authority_imitation_rows=int(data["imitation"].sum()), source_prep_learning_claim=False,
        excluded_features=["previous_action"],
        partial_windows_retained_for_returns=True, physical_generalization_verified=False,
        supervision="actual next-issued hinge effects minus guide anchor AND actual profile source offset")
    path = Path(job["output"]) / "policy.pt"
    digest = save(path, policy, metadata)
    restored, metadata = load(path, digest)
    with torch.no_grad():
        if not torch.equal(prediction, restored.distribution(x).mean.tanh()) or not torch.equal(value, restored.value(x)):
            raise ValueError("Checkpoint output roundtrip failed")
    return dict(complete=True, training=True, physical_success=False, phys_success=False, native_qualified=False,
        kind="training", algorithm="bc", optimizer_updates=budget.actual["optimizer_updates"] - before, native_steps=0,
        checkpoint=str(path), policy_sha256=digest, metadata=metadata,
        imitation_diagnostics=dict(initial_mse=initial, final_mse=final,
            full_windows=int(full_window_mask(arrays["elapsed_s"]).sum()), imitation_rows=int(mask.sum()),
            ignored_source_or_ramp_rows=int((data["authority"] < 1.).sum()), history=history),
        scope="Training-only imitation/value diagnostics, not native whole-route policy qualification")


def transition_reward_scope(reward, elapsed_s, terminated, truncated, info):
    """Validate a returned native reward without inventing unavailable costs."""
    full_window_mask([elapsed_s])
    terminal = bool(_flags([terminated], 1, "terminated")[0])
    truncation = bool(_flags([truncated], 1, "truncated")[0])
    reward = float(_real(reward, (), "returned reward"))
    if (terminal and truncation or info.get("operational_abort") or info.get("resource_abort")
            or any(info.get(k) is not True for k in ("observation_valid", "fatigue_accounting_valid"))
            or info.get("elapsed_s") != elapsed_s or info.get("bootstrap") is not (not terminal)
            or info.get("physical_failure") is True and (not terminal or info.get("physical_success") is not False)
            or info.get("physical_success") is True and (not terminal or info.get("physical_failure") is not False)
            or terminal and not (info.get("physical_success") is True or info.get("physical_failure") is True)):
        raise ValueError("Unmeasured/aborted or malformed native transition")
    measured = info.get("reward_measurement_valid") is True and info.get("cost_measurement_valid") is True
    terms = info.get("reward_terms")
    if measured:
        if (not isinstance(terms, dict) or not terms or any(not isinstance(k, str) for k in terms)
                or not math.isclose(float(_real(list(terms.values()), (len(terms),), "reward terms").sum()), reward,
                                    rel_tol=0., abs_tol=1e-9)):
            raise ValueError("Malformed measured native reward/terms")
        return dict(reward_scope="returned measured native reward", outcome_only=False,
                    reward_measurement_valid=True, cost_measurement_valid=True)
    if (not terminal or truncation or info.get("physical_failure") is not True
            or info.get("physical_success") is not False or info.get("reward_measurement_valid") is not False
            or info.get("cost_measurement_valid") is not False or reward != -5.
            or not isinstance(terms, dict) or set(terms) != {"outcome"}
            or type(terms["outcome"]) not in (int, float) or terms["outcome"] != -5.):
        raise ValueError("Unavailable continuous costs require a verified native terminal outcome-only payoff")
    return dict(reward_scope="returned native physical terminal payoff only; unmeasured costs not zero/measured",
                outcome_only=True, reward_measurement_valid=False, cost_measurement_valid=False)


def active_advantages(advantages, active):
    advantages = _real(advantages, (len(advantages),), "advantages")
    active = _flags(active, len(advantages), "actor active")
    result = np.zeros(len(advantages))
    if active.any():
        selected = advantages[active]
        result[active] = (selected - selected.mean()) / max(selected.std(), 1e-6)
    return result


def active_kl(log_ratio, active):
    log_ratio = _real(log_ratio, (len(log_ratio),), "log ratios")
    active = _flags(active, len(log_ratio), "actor active")
    if not active.any():
        return 0.
    result = float((np.expm1(log_ratio[active]) - log_ratio[active]).mean())
    if not math.isfinite(result):
        raise ValueError("Nonfinite active request KL")
    return result


class PPOContinuation:
    """Future CPU learner. record/flush never step/reset an environment."""
    def __init__(self, policy, job, budget):
        if job.get("kind") != "training" or job.get("config", {}).get("algorithm") != "ppo":
            raise ValueError("PPO requires a PPO reservation")
        _approved_job(job, budget)
        import torch
        if any(p.device.type != "cpu" for p in policy.parameters()):
            raise ValueError("CPU learner only")
        self.policy, self.budget, self.buffer, self.history = policy, budget, [], []
        self.optimizer_calls_completed = 0
        self.collection_cases = json.loads(json.dumps(job["config"]["collection_cases"], allow_nan=False))
        self.optimizer = CPUAdam([
            dict(params=list(policy.actor.parameters()) + [policy.log_std], lr=1e-5),
            dict(params=policy.critic.parameters(), lr=1e-4)])
        self.episode, self.last_next, self.last_time, self.closed, self.aborted = None, None, None, False, False

    def record(self, obs, latent, old_logp, value, reward, elapsed_s, terminated, truncated,
               next_obs, *, episode_id, preaction_time_s, physical_traincase, info):
        """Only a completed, measured interval; operational exceptions are NOT rows."""
        if self.aborted:
            raise ValueError("Aborted collector cannot resume")
        _integer(episode_id, "episode ID")
        if physical_traincase not in self.collection_cases:
            raise ValueError("PPO fitting forbidden for unregistered/heldout physical traincase")
        full_window_mask([elapsed_s])
        terminal, truncation = bool(_flags([terminated], 1, "terminated")[0]), bool(_flags([truncated], 1, "truncated")[0])
        x, following = flatten(observation(obs)), flatten(observation(next_obs))
        latent = _real(latent, (25,), "pre-decoder latent").astype(np.float32)
        if not np.isfinite(latent).all():
            raise ValueError("Nonfinite float32 latent")
        profile = ClimberProfile(**physical_traincase["profile_physical"])
        capabilities = np.array([getattr(profile, k) for k in CAPABILITY_FIELDS], dtype=np.float32)
        if any(not np.array_equal(np.asarray(o["capabilities"], dtype=np.float32), capabilities)
               or not np.all(np.asarray(o["measurement_valid"]) == 1.) for o in (obs, next_obs)):
            raise ValueError("PPO observation does not match its actual physical profile")
        scalars = _real([old_logp, value, reward, preaction_time_s], (4,), "measured transition")
        scope = transition_reward_scope(reward, elapsed_s, terminal, truncation, info)
        if preaction_time_s < 0:
            raise ValueError("Invalid actual preaction time")
        authority = phase_authority(obs)
        if self.episode is not None:
            if episode_id == self.episode:
                if (self.closed or physical_traincase != self.physical_traincase or not np.array_equal(x, self.last_next)
                        or not math.isclose(preaction_time_s, self.last_time, rel_tol=0., abs_tol=1e-9)):
                    raise ValueError("Broken actual episode continuity")
            elif not self.closed or episode_id <= self.episode:
                raise ValueError("Reset without actual terminal/truncation")
        self.buffer.append(dict(x=x, latent=latent, logp=float(scalars[0]), value=float(scalars[1]),
            reward=float(scalars[2]), elapsed=elapsed_s, terminated=terminal, truncated=truncation,
            next_x=following, episode=episode_id, authority=authority, actor_active=authority > 0.,
            measured_costs=info.get("measured_costs"), **scope))
        self.episode, self.last_next, self.last_time, self.closed = episode_id, following, preaction_time_s + elapsed_s, terminal or truncation
        self.physical_traincase = physical_traincase

    def discard_abort(self):
        """Preserve/report the external failure; no fake terminal or bootstrap."""
        count = len(self.buffer)
        self.buffer.clear()
        self.aborted = True
        return dict(discarded_transitions=count, operational_abort=True, fabricated_terminal=False)

    def flush(self):
        """Call at EVERY normal collection end, including a nonterminal short tail."""
        if self.aborted:
            raise ValueError("Cannot optimize an operationally aborted collection")
        if not self.buffer:
            return None
        import torch
        b = self.buffer
        x, z, old, values, next_x = (torch.tensor(np.asarray(v), dtype=torch.float32, device="cpu") for v in
            ([r["x"] for r in b], [r["latent"] for r in b], [r["logp"] for r in b],
             [r["value"] for r in b], [r["next_x"] for r in b]))
        with torch.no_grad():
            replay = float((self.policy.log_prob(x, z) - old).abs().max())
            value_replay = float((self.policy.value(x) - values).abs().max())
            next_values = self.policy.value(next_x).numpy()
        if not math.isfinite(replay) or replay > LOGP_REPLAY_TOLERANCE or not math.isfinite(value_replay) or value_replay > 2e-4:
            raise ValueError("On-policy pre-decoder logp/value replay mismatch")
        adv, returns = duration_gae([r["reward"] for r in b], values.numpy(), next_values,
            [r["elapsed"] for r in b], [r["terminated"] for r in b], [r["truncated"] for r in b], [r["episode"] for r in b])
        active = torch.tensor([r["actor_active"] for r in b], dtype=torch.bool, device="cpu")
        actor_parameters = list(self.policy.actor.parameters()) + [self.policy.log_std]
        frozen_actor = None if active.any() else [p.detach().clone() for p in actor_parameters]
        normalized = torch.tensor(active_advantages(adv, active.numpy()), dtype=torch.float32, device="cpu")
        target = torch.tensor(returns, dtype=torch.float32, device="cpu")
        updates, max_kl = 0, 0.
        for _ in range(2):
            for idx in torch.randperm(len(x), device="cpu").split(64):
                critic = (self.policy.value(x[idx]) - target[idx]).square().mean()
                actor_idx = idx[active[idx]]
                loss = .5 * critic
                if len(actor_idx):
                    ratio = (self.policy.log_prob(x[actor_idx], z[actor_idx]) - old[actor_idx]).exp()
                    actor = -torch.minimum(ratio * normalized[actor_idx], ratio.clamp(.9, 1.1) * normalized[actor_idx]).mean()
                    loss = loss + actor
                # With no active rows there is no actor graph, not even a zero
                # actor loss: CPUAdam must skip its old moments via grad=None.
                _step(torch, self.policy, self.optimizer, loss, self.budget, .5)
                updates += 1
                self.optimizer_calls_completed += 1
                with torch.no_grad():
                    if active.any():
                        log_ratio = self.policy.log_prob(x[active], z[active]) - old[active]
                        kl = active_kl(log_ratio.numpy(), np.ones(int(active.sum()), dtype=bool))
                    else:
                        kl = 0.
                if not math.isfinite(kl):
                    raise ValueError("Nonfinite PPO KL")
                max_kl = max(max_kl, kl)
                if kl > .02:
                    break
            if max_kl > .02:
                break
        if frozen_actor is not None and any(not torch.equal(p.detach(), prior) for p, prior in zip(actor_parameters, frozen_actor)):
            raise ValueError("Inactive-only PPO buffer changed actor parameters")
        result = dict(transitions=len(b), optimizer_updates=updates, old_logp_replay_max_error=replay,
                       logp_replay_tolerance=LOGP_REPLAY_TOLERANCE, actor_active_rows=int(active.sum()),
                       outcome_only_rows=sum(r["outcome_only"] for r in b),
                      maximum_sampled_kl=max_kl, nonterminal_boundary=not self.closed, training=True,
                      physical_success=False, native_qualified=False)
        self.history.append(result)
        self.buffer.clear()
        return result
