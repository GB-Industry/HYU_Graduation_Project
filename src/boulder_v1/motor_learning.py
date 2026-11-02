"""Small CPU residual BC/PPO model. Native control remains in MotorEnv.

The policy samples residual REQUESTS. The deterministic guide composition and
native motor projection are environment transforms, not policy likelihoods.
Only executed causal teacher actions supply BC labels; no sparse torque relabel.
"""
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from .motor_skill import OBSERVATION_SHAPES, MotorSkillSpec
from .motor_teacher import CommandGuide, rate_request

KEYS = tuple(OBSERVATION_SHAPES)


def skill_context(obs):
    """Smooth learned LF authority after ACTUAL separation; support stays prior."""
    weights = np.zeros(25, dtype=np.float32)
    if obs["contact_state"][2, 3] != 1.:
        return weights
    duration = float(obs["contact_timers"][2, 0])
    s = np.clip((duration - .1) / .2, 0., 1.)
    blend = s ** 3 * (10. - 15. * s + 6. * s * s)
    weights[13:19] = blend
    return weights


def physical_scales():
    values = {key: np.ones(shape, dtype=np.float32) for key, shape in OBSERVATION_SHAPES.items()}
    for key in ("joint_position", "reference_position", "joint_ranges"):
        values[key][...] = math.pi
    values["gravity_body"][...] = 9.81
    values["motor_limits"][...] = 200.
    values["capabilities"][-3:] = (850., .01, .05)
    values["hand_state"][:, :2] = 850.
    values["foot_state"][:, 0] = 800.
    values["foot_state"][:, 1] = .01
    values["contact_timers"][...] = 10.
    values["clocks"][...] = (20., 10., 60.)
    return flatten(values)


def flatten(obs):
    value = np.concatenate([np.asarray(obs[k], dtype=np.float32).ravel() for k in KEYS])
    if not np.isfinite(value).all():
        raise ValueError("Nonfinite policy observations")
    return value


class ResidualPolicy(nn.Module):
    def __init__(self, mean, scale, units=None, feature_mask=None):
        super().__init__()
        mean, scale = torch.as_tensor(mean, dtype=torch.float32), torch.as_tensor(scale, dtype=torch.float32)
        if mean.ndim != 1 or scale.shape != mean.shape or not torch.isfinite(mean).all() or not torch.all(scale > 0):
            raise ValueError("Invalid frozen training-only normalization")
        self.register_buffer("obs_mean", mean)
        self.register_buffer("obs_scale", scale)
        self.register_buffer("physical_scale", torch.ones_like(mean) if units is None else torch.as_tensor(units, dtype=torch.float32))
        self.register_buffer("feature_mask", torch.ones_like(mean) if feature_mask is None else torch.as_tensor(feature_mask, dtype=torch.float32))
        self.actor = nn.Sequential(nn.Linear(len(mean), 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 25))
        self.critic = nn.Sequential(nn.Linear(len(mean), 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)
        self.log_std = nn.Parameter(torch.full((25,), math.log(.001)))

    def features(self, obs):
        return torch.clamp((obs / self.physical_scale - self.obs_mean) / self.obs_scale, -10., 10.) * self.feature_mask

    def distribution(self, obs):
        mean = self.actor(self.features(obs))
        return Normal(mean, self.log_std.clamp(-9., -2.).exp())

    def value(self, obs):
        return self.critic(self.features(obs)).squeeze(-1)

    def log_prob(self, obs, latent, mask=None):
        correction = 2. * (math.log(2.) - latent - torch.nn.functional.softplus(-2. * latent))
        terms = self.distribution(obs).log_prob(latent) - correction
        return (terms if mask is None else terms * mask).sum(-1)

    @torch.no_grad()
    def request(self, obs, *, sample=False, mask=None):
        vector = torch.from_numpy(flatten(obs))[None, :]
        distribution = self.distribution(vector)
        latent = distribution.sample() if sample else distribution.mean
        residual = latent.tanh()[0].numpy().copy()
        mask_tensor = None if mask is None else torch.tensor(mask, dtype=torch.float32)[None, :]
        return residual, latent[0].numpy().copy(), float(self.log_prob(vector, latent, mask_tensor)[0]), float(self.value(vector)[0])


def compose(nominal, residual):
    nominal, residual = np.asarray(nominal, dtype=np.float32), np.asarray(residual, dtype=np.float32)
    if nominal.shape != (26,) or residual.shape != (25,) or not np.isfinite(residual).all() or np.any(np.abs(residual) > 1.):
        raise ValueError("Invalid residual request")
    action = nominal.copy()
    action[:25] = np.clip(action[:25] + 2. * residual, -1., 1.)
    action[-1] = 0.  # This learned skill is LF only; hand control is not trained.
    return action


def offset_action(env, guide, request):
    """A learned JOINT-reference offset, never a native-state assignment."""
    request = np.asarray(request, dtype=np.float32)
    if request.shape != (25,) or not np.isfinite(request).all() or np.any(np.abs(request) > 1.):
        raise ValueError("Invalid offset request")
    profile_offset = np.asarray(env.reference.qpos)[env._qi] - guide.positions[0]
    goal = guide.sample(guide.positions, guide.time(env, env.spec.policy_period_s)) + profile_offset + .05 * request
    return rate_request(np.asarray(env.q_ref)[env._qi], np.asarray(env.qd_ref)[env._vi], goal,
        dt=env.spec.timestep_s, steps=env.spec.frame_skip).astype(np.float32)


def save(path, policy, metadata):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    torch.save(dict(format_version="motor_residual_policy_v1", state_dict=policy.state_dict(),
        metadata=metadata, observation_keys=list(KEYS)), path)


def load(path, expected_sha):
    path = Path(path)
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_sha:
            raise ValueError("Checkpoint identity changed")
    value = torch.load(path, map_location="cpu", weights_only=True)
    if value["format_version"] != "motor_residual_policy_v1" or tuple(value["observation_keys"]) != KEYS:
        raise ValueError("Incompatible policy ABI")
    state = value["state_dict"]
    policy = ResidualPolicy(state["obs_mean"], state["obs_scale"], state["physical_scale"], state["feature_mask"])
    policy.load_state_dict(state, strict=True)
    policy.eval()
    return policy, value["metadata"]


def advantages(rewards, values, discounts, terminals, bootstrap, lam=.98):
    if not len(rewards) == len(values) == len(discounts) == len(terminals):
        raise ValueError("GAE vectors must share the actual transition count")
    result = np.zeros(len(rewards), dtype=np.float64)
    following, carry = float(bootstrap), 0.
    for i in range(len(rewards) - 1, -1, -1):
        alive = 0. if terminals[i] else 1.
        duration_fraction = math.log(discounts[i]) / math.log(.999)
        delta = rewards[i] + discounts[i] * alive * following - values[i]
        carry = delta + discounts[i] * (lam ** duration_fraction) * alive * carry
        result[i], following = carry, values[i]
    returns = result + np.asarray(values)
    if not np.isfinite(result).all() or not np.isfinite(returns).all():
        raise ValueError("Nonfinite duration-consistent GAE")
    return result, returns


def train_bc(job, budget):
    """Offline fit to ONE executed LF teacher, not environment generalization."""
    torch.set_num_threads(1)
    torch.manual_seed(101)
    config = job["config"]
    teacher = Path(config["dataset"])
    protocol = json.loads((Path(__file__).resolve().parents[2] / "configs/macro2_resume_learning_protocol_v2.json").read_text())
    if teacher.name != protocol["qualified_teacher_job"] or config["dataset_files"]["result.json"] != protocol["teacher_result_sha256"] \
            or config["dataset_files"]["causal_transitions.npz"] != protocol["teacher_transitions_sha256"]:
        raise ValueError("BC is bound to the independently qualified causal teacher")
    result = json.loads((teacher / "result.json").read_text())
    if (not result.get("complete") or not result.get("sources_unchanged") or not result.get("foot_success")
            or not result.get("physical_success") or result.get("problems")
            or result.get("native_steps") != result.get("fatigue_updates")):
        raise ValueError("No qualified causal LF teacher")
    for filename, digest in config["dataset_files"].items():
        with (teacher / filename).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError("Teacher data identity changed")
    baseline = Path(config["guide"])
    guide = CommandGuide(baseline, expected_sha256=config["guide_sha256"], expected_bundle=config["guide_files"])
    with np.load(teacher / "causal_transitions.npz", allow_pickle=False) as data:
        observations = [{key: data["obs__" + key][i] for key in KEYS} for i in range(len(data["actions"]))]
        x = np.stack([flatten(o) for o in observations])
        actions = data["actions"].astype(np.float32)
        rewards = data["rewards"].copy()
        terminals = data["terminated"].copy()
    spec = MotorSkillSpec(timestep_s=.002, episode_s=16.)
    fake = SimpleNamespace(_move_index=0, _task_moves=1, spec=spec, data=SimpleNamespace(time=2.))
    nominal, anchors = [], []
    for i, row in enumerate(result["decisions"]):
        fake.data.time = (result["physical_metrics"]["source"]["end_time_s"] if i == 0
            else result["decisions"][i - 1]["info"]["native_time_s"])
        nominal.append(guide.nominal_action(fake))
        anchors.append(guide.sample(guide.positions, guide.time(fake, spec.policy_period_s)))
    nominal = np.stack(nominal)
    targets = (actions[:, :25] - nominal[:, :25]) / 2.
    if len(x) != len(result["decisions"]) or not np.isfinite(targets).all() or np.any(np.abs(targets) > 1.000001):
        raise ValueError("Causal action/composition label mismatch")
    reconstructed = np.clip(nominal[:, :25] + 2. * targets, -1., 1.)
    if not np.allclose(reconstructed, actions[:, :25], rtol=0., atol=2e-7):
        raise ValueError("Residual labels do not reconstruct executed requests")
    actual_count = len(x)
    offset_fit = config.get("offset_fit", False)
    if offset_fit:
        if config.get("reference_augmentation", 0):
            raise ValueError("Offset cloning uses only the actually executed command targets")
        q_indices = np.asarray(result["physical_metrics"]["model"]["qpos_indices"])
        produced = np.stack([np.asarray(row["info"]["issued_q_ref"])[q_indices] for row in result["decisions"]])
        targets = (produced - np.stack(anchors)) / .05
        if np.any(np.abs(targets) > 1.):
            raise ValueError("Observed next-reference offsets exceed declared decoder range")
    parent_rows = list(range(actual_count))
    augmented, queried, rejected_queries = [], [], 0
    augmentations = config.get("reference_augmentation", 0)
    if type(augmentations) is not int or not 0 <= augmentations <= 32:
        raise ValueError("Reference-query augmentation must be an explicit bounded integer")
    if augmentations:
        import mujoco
        from .reference_control import next_motor_bounds
        model = mujoco.MjModel.from_xml_path(str(teacher / "model.xml"))
        qi = model.jnt_qposadr[model.actuator_trnid[:, 0]]
        vi = model.jnt_dofadr[model.actuator_trnid[:, 0]]
        ranges = model.jnt_range[model.actuator_trnid[:, 0]]
        with np.load(baseline / "legacy_command_guide.npz", allow_pickle=False) as data:
            initial = data["reference"][0].copy()
        random = np.random.default_rng(202)
        for _ in range(augmentations):
            for i, row in enumerate(result["decisions"]):
                source = initial.copy() if i == 0 else np.array(result["decisions"][i - 1]["info"]["issued_q_ref"])
                velocity = np.zeros(model.nv) if i == 0 else np.array(result["decisions"][i - 1]["info"]["issued_qd_ref"])
                source[qi] = np.clip(source[qi] + random.normal(0., .0005, 25), ranges[:, 0] + 1e-5, ranges[:, 1] - 1e-5)
                velocity[vi] = np.clip(velocity[vi] + random.normal(0., .005, 25), -.5, .5)
                try:
                    next_motor_bounds(model, source, velocity, spec.timestep_s)
                except ValueError:
                    rejected_queries += 1
                    continue
                endpoint = np.array(row["info"]["issued_q_ref"])[qi]
                request = rate_request(source[qi], velocity[vi], endpoint, dt=spec.timestep_s,
                    steps=round(row["info"]["elapsed_s"] / spec.timestep_s)).astype(np.float32)
                observation_query = {k: np.asarray(v).copy() for k, v in observations[i].items()}
                observation_query["reference_position"] = source[qi].astype(np.float32)
                observation_query["reference_velocity"] = velocity[vi].astype(np.float32)
                augmented.append(observation_query)
                queried.append(request)
                parent_rows.append(i)
        if augmented:
            observations.extend(augmented)
            x = np.concatenate((x, np.stack([flatten(o) for o in augmented])))
            actions = np.concatenate((actions, np.asarray(queried)))
            nominal = nominal[np.asarray(parent_rows)]
            targets = (actions[:, :25] - nominal[:, :25]) / 2.
            np.savez_compressed(Path(job["output"]) / "counterfactual_reference_queries.npz",
                observations=np.stack([flatten(o) for o in augmented]), requested_actions=np.asarray(queried),
                parent_rows=np.asarray(parent_rows[actual_count:]))
    # Temporal blocks are an imitation diagnostic ONLY, never physical holdouts.
    validation = (np.asarray(parent_rows) // 32) % 5 == 0
    effect_fit = config.get("effect_fit", False) or offset_fit
    train = np.ones(len(x), dtype=bool) if effect_fit else ~validation
    if not terminals[-1] or np.any(terminals[:-1]) or any(not row["info"]["observation_valid"] for row in result["decisions"]):
        raise ValueError("Require one complete, available causal teacher episode")
    units = physical_scales()
    normalized = x / units
    mean = normalized[train].mean(0)
    spread = normalized[train].std(0)
    scale = np.maximum(spread, .05)
    policy = ResidualPolicy(mean, scale, units, spread >= 1e-6)
    # Cheap numerical identities precede real optimizer calls.
    _, check_returns = advantages([1., 2.], [.5, .75], [.999, .9995], [False, True], 99., lam=1.)
    if not np.allclose(check_returns, [1. + .999 * 2., 2.], rtol=0., atol=1e-10):
        raise ValueError("Terminal/duration GAE identity failed")
    # A constant training channel has supplied no evidence for a learned
    # dependency. Do not generalize via its random, untrained initial weights.
    constant = torch.from_numpy(spread < 1e-6)
    with torch.no_grad():
        policy.actor[0].weight[:, constant] = 0.
        policy.critic[0].weight[:, constant] = 0.
    tensor, labels = torch.from_numpy(x), torch.from_numpy(targets)
    dt = [row["info"]["elapsed_s"] for row in result["decisions"]]
    discounts = np.array([spec.discount(value) for value in dt])
    _, returns = advantages(rewards, np.zeros(actual_count), discounts, terminals, 0., lam=1.)
    returns = torch.tensor(np.r_[returns, np.zeros(len(x) - actual_count)], dtype=torch.float32)
    value_mask = torch.tensor(np.r_[np.ones(actual_count), np.zeros(len(x) - actual_count)], dtype=torch.float32)
    weights = torch.tensor(np.where(np.linalg.norm(actions[:, :25], axis=1) > .005, 1., .1), dtype=torch.float32)
    weights[actual_count:] *= .2
    if offset_fit:
        weights[np.asarray(dt) < spec.policy_period_s - 1e-12] = 0.  # Censored final command window; retain actual returns.
    prior_rates = np.stack([o["reference_velocity"] for o in observations])
    duration = np.asarray(dt)[np.asarray(parent_rows)][:, None]
    lo, hi = actions[:, :25].copy(), actions[:, :25].copy()
    upper_ramp = 2. * (prior_rates + 2. * duration + 2e-8)
    lower_ramp = 2. * (prior_rates - 2. * duration - 2e-8)
    positive = actions[:, :25] > upper_ramp
    negative = actions[:, :25] < lower_ramp
    lo[positive], hi[positive] = upper_ramp[positive], 1.
    lo[negative], hi[negative] = -1., lower_ramp[negative]
    lower, upper = torch.tensor(lo, dtype=torch.float32), torch.tensor(hi, dtype=torch.float32)
    nominal_tensor = torch.from_numpy(nominal[:, :25])
    def effect_error(prediction, index):
        full = (nominal_tensor[index] + 2. * prediction).clamp(-1., 1.)
        return torch.relu(lower[index] - full) ** 2 + torch.relu(full - upper[index]) ** 2
    joint_weights = torch.ones(25)
    joint_weights[[7, 12, 16, 22]] = 5.
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
    rng = np.random.default_rng(101)
    with torch.no_grad():
        initial = float(((policy.distribution(tensor).mean.tanh() - labels) ** 2).mean())
    history, best, best_state, best_step = [], float("inf"), None, 0
    for update in range(config.get("updates", 2000)):
        indices = rng.choice(np.flatnonzero(train), size=min(128, int(train.sum())), replace=True)
        idx = torch.tensor(indices)
        prediction = policy.distribution(tensor[idx]).mean.tanh()
        errors = effect_error(prediction, idx) if effect_fit and not offset_fit else (prediction - labels[idx]) ** 2
        actor_loss = (errors * joint_weights).mean(-1)
        actor_loss = (actor_loss * weights[idx]).mean()
        value_loss = (((policy.value(tensor[idx]) - returns[idx]) ** 2) * value_mask[idx]).sum() / value_mask[idx].sum().clamp(min=1.)
        loss = actor_loss + .1 * value_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if not torch.isfinite(loss) or any(p.grad is not None and not torch.isfinite(p.grad).all() for p in policy.parameters()):
            raise ValueError("Nonfinite BC gradients/loss")
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.)
        budget.charge("optimizer_updates")
        optimizer.step()
        if update % 100 == 0 or update + 1 == config.get("updates", 2000):
            with torch.no_grad():
                predictions = policy.distribution(tensor).mean.tanh()
                error = effect_error(predictions, torch.arange(len(x))) if effect_fit and not offset_fit else (predictions - labels) ** 2
                validation_loss = float(error[validation].mean())
                history.append(dict(update=update + 1, train_mse=float(error[train].mean()), validation_mse=validation_loss))
                actual_error = error[:actual_count]
                if offset_fit:
                    actual_error = actual_error[np.asarray(dt) >= spec.policy_period_s - 1e-12]
                selection = float(actual_error.mean()) if effect_fit else validation_loss
                if selection < best:
                    best = selection
                    best_step = update + 1
                    best_state = {k: v.detach().clone() for k, v in policy.state_dict().items()}
    policy.load_state_dict(best_state)
    path = Path(job["output"]) / "policy.pt"
    metadata = dict(training="residual_bc_plus_supervised_teacher_value", native_training_episodes=0,
        teacher=str(teacher), guide=str(baseline), updates=budget.actual["optimizer_updates"],
        selected_update=best_step, constant_input_columns_zeroed=int(constant.sum()),
        fit_objective="observed next-issued-reference offset" if offset_fit else "all-row conservative action-effect equivalence" if effect_fit else "requested residual MSE with temporal diagnostic validation",
        decoder="joint_reference_offset_0.05rad" if offset_fit else "rate_residual",
        temporal_blocks_are_training_data=bool(effect_fit),
        constant_training_capability_channels_are_not_learned=True,
        actual_causal_teacher_rows=actual_count, counterfactual_reference_queries=len(augmented),
        rejected_model_histories=rejected_queries,
        model_query_scope="Unexecuted controller-state perturbations aimed at recorded next references; no synthetic rewards, outcomes or physical success labels",
        skills=["LEFT_FOOT"], physical_generalization_verified=False,
        action_semantics="tanh Gaussian joint-reference offset requests in +/-0.05rad, decoded through bounded rate fitting" if offset_fit
            else "tanh Gaussian residual requests; full rate=clip(nominal velocity+2*residual); native projection is environmental",
        supervision_scope="Actual next-issued motor-reference effects, not claimed executed offset requests" if offset_fit else "Executed rate-request coordinate transform")
    save(path, policy, metadata)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    restored, _ = load(path, digest)
    with torch.no_grad():
        final_predictions = policy.distribution(tensor).mean.tanh()
        if not torch.equal(final_predictions, restored.distribution(tensor).mean.tanh()):
            raise ValueError("Checkpoint prediction round trip failed")
    diagnostic = None
    if effect_fit:
        import mujoco
        from .motor_skill import motor_knot
        model = mujoco.MjModel.from_xml_path(str(teacher / "model.xml"))
        qi = model.jnt_qposadr[model.actuator_trnid[:, 0]]
        vi = model.jnt_dofadr[model.actuator_trnid[:, 0]]
        with np.load(baseline / "legacy_command_guide.npz", allow_pickle=False) as data:
            first = data["reference"][0].copy()
        predicted_full = np.stack([compose(a, u) for a, u in zip(nominal, final_predictions.numpy())]) if not offset_fit else None
        teacher_errors, model_errors = [], []
        for i, row in enumerate(result["decisions"]):
            previous = first if i == 0 else np.array(result["decisions"][i - 1]["info"]["issued_q_ref"])
            previous_rate = np.zeros(model.nv) if i == 0 else np.array(result["decisions"][i - 1]["info"]["issued_qd_ref"])
            endpoints = []
            predicted_request = predicted_full[i] if not offset_fit else rate_request(previous[qi], previous_rate[vi],
                anchors[i] + .05 * final_predictions[i].numpy(), dt=spec.timestep_s, steps=spec.frame_skip).astype(np.float32)
            for action in (actions[i], predicted_request):
                pose, velocity = previous.copy(), previous_rate.copy()
                for _ in range(round(row["info"]["elapsed_s"] / spec.timestep_s)):
                    knot = motor_knot(model, pose, velocity, action, dt=spec.timestep_s)
                    pose, velocity = np.array(knot.q_ref), np.array(knot.qd_ref)
                endpoints.append(pose[qi])
            actual = np.array(row["info"]["issued_q_ref"])[qi]
            teacher_errors.append(np.max(np.abs(endpoints[0] - actual)))
            model_errors.append(np.max(np.abs(endpoints[1] - actual)))
        if max(teacher_errors) > 1e-9:
            raise ValueError("Teacher motor-reference replay does not match executed history")
        diagnostic = dict(scope="One-decision reference math replay only, NOT physical rollout", native_steps=0,
            teacher_replay_max_error_rad=float(max(teacher_errors)),
            cloned_one_decision_reference_max_error_rad=float(max(model_errors)),
            cloned_one_decision_reference_error_rms_rad=float(np.sqrt(np.mean(np.square(model_errors)))))
    return dict(complete=True, training=True, kind="BC", initial_residual_mse=initial,
        final_residual_mse=float(((final_predictions - labels) ** 2).mean()), history=history,
        output_change_rms=float(torch.sqrt((final_predictions ** 2).mean())),
        action_effect_equivalence_mse=None if offset_fit else float(effect_error(final_predictions, torch.arange(len(x))).mean()),
        nonidentifiable_request_fraction=float(np.mean(positive | negative)), reference_replay=diagnostic,
        policy_sha256=digest, checkpoint=str(path), metadata=metadata, native_steps=0,
        scope="One physical teacher trajectory plus explicitly labeled model queries if configured. Native policy performance and generalization are NOT inferred.")


class PPOContinuation:
    """One continuous native episode; no autoreset to fill a rollout buffer."""
    def __init__(self, policy, budget):
        self.policy, self.budget, self.buffer, self.history = policy, budget, [], []
        self.optimizer = torch.optim.Adam([
            dict(params=list(policy.actor.parameters()) + [policy.log_std], lr=2e-6),
            dict(params=policy.critic.parameters(), lr=1e-4)])
        self.spec = MotorSkillSpec()

    def record(self, observation, latent, logp, value, reward, elapsed, terminal, next_observation, mask=None):
        if elapsed <= 0:
            raise ValueError("No zero-time PPO transition is admitted")
        self.buffer.append((flatten(observation), latent, logp, value, reward, self.spec.discount(elapsed), terminal,
            np.ones(25, dtype=np.float32) if mask is None else np.asarray(mask, dtype=np.float32)))
        if len(self.buffer) >= 128 or terminal:
            self.update(next_observation, terminal)

    def update(self, next_observation, terminal):
        if not self.buffer:
            return
        values = np.array([r[3] for r in self.buffer])
        with torch.no_grad():
            bootstrap = 0. if terminal else float(self.policy.value(torch.from_numpy(flatten(next_observation))[None, :])[0])
        adv, returns = advantages([r[4] for r in self.buffer], values, [r[5] for r in self.buffer],
            [r[6] for r in self.buffer], bootstrap)
        x = torch.tensor(np.stack([r[0] for r in self.buffer]))
        z = torch.tensor(np.stack([r[1] for r in self.buffer]), dtype=torch.float32)
        old = torch.tensor([r[2] for r in self.buffer], dtype=torch.float32)
        masks = torch.tensor(np.stack([r[7] for r in self.buffer]))
        target = torch.tensor(returns, dtype=torch.float32)
        normalized = torch.tensor((adv - adv.mean()) / max(adv.std(), 1e-6), dtype=torch.float32)
        with torch.no_grad():
            replay = float(torch.max(torch.abs(self.policy.log_prob(x, z, masks) - old)))
        if replay > .02:
            raise ValueError("On-policy old log probabilities do not reproduce: " + str(replay))
        updates, max_kl = 0, 0.
        for _ in range(2):
            for idx in torch.randperm(len(x)).split(64):
                ratio = torch.exp(self.policy.log_prob(x[idx], z[idx], masks[idx]) - old[idx])
                actor_loss = -torch.minimum(ratio * normalized[idx], ratio.clamp(.9, 1.1) * normalized[idx]).mean()
                value_loss = ((self.policy.value(x[idx]) - target[idx]) ** 2).mean()
                loss = actor_loss + .5 * value_loss
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if not torch.isfinite(loss) or any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.policy.parameters()):
                    raise ValueError("Nonfinite PPO loss/gradients")
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), .5)
                self.budget.charge("optimizer_updates")
                self.optimizer.step()
                updates += 1
                with torch.no_grad():
                    log_ratio = self.policy.log_prob(x, z, masks) - old
                    kl = float(((log_ratio.exp() - 1.) - log_ratio).mean())
                if not math.isfinite(kl):
                    raise ValueError("Nonfinite PPO KL")
                max_kl = max(max_kl, kl)
                if kl > .02:
                    break
            if max_kl > .02:
                break
        self.history.append(dict(transitions=len(x), optimizer_calls=updates, old_logp_replay_max_error=replay,
            maximum_sampled_kl=max_kl, bootstrap=bootstrap, terminal=bool(terminal)))
        self.buffer.clear()
