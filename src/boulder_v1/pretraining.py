"""Stage6B1 declarations and finite-horizon interface, not a PPO implementation.

Scope A is ONLY the three B0 grip/endurance profiles and three quality tasks at
baseline geometry (nine cells, 18 native A/B witnesses, 14 goals). Readiness of
this bounded definition neither requires Scope B coverage nor authorizes a run.
Scope B is an exploratory morphology/ROM declaration, not a training factory.
High-fatigue pressure combinations and continuous parameter sampling are excluded.
Training scopes A/B are distinct from the external B0 route witnesses A/B. Strong
profiles complete both routes; weak asymmetric choices follow actual depleted
capacity/reference admission, not route-specific rewards or wrapper prescriptions.

The objective is ordinary decision-time PPO: gamma=.99 and GAE lambda=.95 per
macro-action, including zero-time invalid/rejected decisions. This is explicitly
NOT duration-aware return/GAE. Stage6A rewards are forwarded unchanged; high-water
credit is not gamma-corrected potential shaping and has no policy-invariance claim.

The scoped wrapper intentionally makes the observed action/native-time budgets
intrinsic terminal horizons, with zero terminal critic bootstrap. Goal, physical
failure and numerical corruption also have zero bootstrap. A nonterminal rollout
boundary or an external TimeLimit truncation still bootstraps normally. Native
budget checks remain at action boundaries, so an indivisible move may overrun the
time budget. The base environment's historical flags and native state are untouched.
"""
from dataclasses import dataclass, replace
import math
from numbers import Real
from types import MappingProxyType
from typing import Mapping

import gymnasium as gym

from .rl_env import BoulderEnv
from .rl_fixture import TaskConfig
from .schema import ClimberProfile


@dataclass(frozen=True)
class ScopeCase:
    name: str
    profile: ClimberProfile
    task_name: str
    task: TaskConfig


@dataclass(frozen=True)
class TrainingScope:
    name: str
    adaptation: tuple[str, ...]
    profiles: Mapping[str, ClimberProfile]
    tasks: Mapping[str, TaskConfig]
    case_index: Mapping[tuple[str, str], ScopeCase]
    training_ready: bool
    evidence: str

    def __post_init__(self):
        object.__setattr__(self, "adaptation", tuple(self.adaptation))
        for key in ("profiles", "tasks", "case_index"):
            object.__setattr__(self, key, MappingProxyType(dict(getattr(self, key))))


GRIP_PROFILES = MappingProxyType({
    "typical_g850_f0.01_r0.05": ClimberProfile("typical_g850_f0.01_r0.05"),
    "typical_g425_f0.05_r0.02": ClimberProfile(
        "typical_g425_f0.05_r0.02", grip_capacity=425., grip_fatigue_rate=.05,
        grip_recovery_rate=.02),
    "typical_g425_f0.05_r0.1": ClimberProfile(
        "typical_g425_f0.05_r0.1", grip_capacity=425., grip_fatigue_rate=.05,
        grip_recovery_rate=.1),
})
SCOPE_TASKS = MappingProxyType({
    "symmetric": TaskConfig(1., 1.),
    "left_grip_easy": TaskConfig(1., .3),
    "right_grip_easy": TaskConfig(.3, 1.),
})
SCOPE_A = TrainingScope(
    name="A", adaptation=("grip_capacity", "grip_fatigue_rate", "grip_recovery_rate"),
    profiles=GRIP_PROFILES, tasks=SCOPE_TASKS,
    case_index={(key, task_name): ScopeCase(f"{key}/{task_name}", profile, task_name, task)
                for key, profile in GRIP_PROFILES.items() for task_name, task in SCOPE_TASKS.items()},
    training_ready=True,
    evidence="outputs/stage6b0-strategies-primary/report.json: nine cells, 18 valid native sources/records, "
             "14 goals at 2 ms. Each cell has a goal witness; not all routes succeed.",
)

# Match the controlled B0/diagnosis endurance settings; only limbs or ROM vary.
_morphology_base = ClimberProfile("baseline", grip_recovery_rate=.1)
MORPHOLOGY_PROFILES = MappingProxyType({
    "baseline": _morphology_base,
    **{name: replace(_morphology_base, name=name,
                     upper_arm_length=_morphology_base.upper_arm_length * scale,
                     forearm_length=_morphology_base.forearm_length * scale,
                     thigh_length=_morphology_base.thigh_length * scale,
                     shin_length=_morphology_base.shin_length * scale)
       for name, scale in (("longer", 1.05), ("shorter", .95))},
    "typical_rom95": replace(_morphology_base, name="typical_rom95", rom_scale=.95),
})
SCOPE_B = TrainingScope(
    name="B", adaptation=("limb_lengths", "rom_scale"), profiles=MORPHOLOGY_PROFILES,
    tasks={"symmetric": SCOPE_TASKS["symmetric"]},
    case_index={(key, "symmetric"): ScopeCase(f"{key}/symmetric", profile, "symmetric",
                                            SCOPE_TASKS["symmetric"])
                for key, profile in MORPHOLOGY_PROFILES.items()},
    training_ready=False,
    evidence="EXPLORATORY: longer native stance-foot LOAD slip 0.010086 > 0.01 m/s; "
             "shorter exhausts three local ROM-limited candidates; ROM .95 final-hand "
             "local solve remains unresolved. Source admission is not goal coverage.",
)
TRAINING_SCOPES = MappingProxyType({"A": SCOPE_A, "B": SCOPE_B})
PPO_CONTRACT = MappingProxyType({
    "discount_contract": "ordinary_per_action", "gamma": .99, "gae_lambda": .95,
    "duration_aware": False, "intrinsic_budget_terminal": True,
    "terminal_bootstrap": 0., "nonterminal_rollout_bootstrap": True,
    "external_truncation_bootstrap": True, "reward_unchanged": True,
    "max_actions": 12, "max_time_s": 120., "timestep_s": .002,
    "training_authorized": False, "training_started": False,
})


def scope_cases(scope_key="A"):
    """Enumerate the finite declaration; never generate parameter combinations."""
    if not isinstance(scope_key, str) or scope_key not in TRAINING_SCOPES:
        raise ValueError("scope_key must name A or B")
    return tuple(TRAINING_SCOPES[scope_key].case_index.values())


class BoundedGripEnv(gym.Wrapper):
    """One immutable Scope A selection for the lifetime of a native environment.

    Select/sample named cases outside this wrapper when constructing episodes;
    reset seed is forwarded deterministically, not used to switch genotype/task
    or sample an unvalidated source pose. Nonempty reset options are unsupported.
    Physical observations, references, masks, rewards and diagnostics are owned by
    BoulderEnv. No route label or future-success value is an observation feature.
    """

    def __init__(self, profile_key, task_key="symmetric", *, max_actions=12,
                 max_time_s=120., record_samples=False):
        if (not isinstance(profile_key, str) or not isinstance(task_key, str)
                or (profile_key, task_key) not in SCOPE_A.case_index):
            raise ValueError("Select a named profile_key/task_key cell from Scope A")
        if isinstance(max_actions, bool) or not isinstance(max_actions, int) or not 1 <= max_actions <= 12:
            raise ValueError("Scope A max_actions must be an integer in [1, 12]")
        if (isinstance(max_time_s, bool) or not isinstance(max_time_s, Real)
                or not math.isfinite(max_time_s) or not 0 < max_time_s <= 120.):
            raise ValueError("Scope A max_time_s must be finite and in (0, 120]")
        if not isinstance(record_samples, bool):
            raise TypeError("record_samples must be a bool")
        self._case = SCOPE_A.case_index[(profile_key, task_key)]
        super().__init__(BoulderEnv(
            self.case.profile, task=self.case.task, execution_mode="training",
            fatigue_enabled=True, timestep=.002, max_actions=max_actions,
            max_time_s=float(max_time_s), record_samples=record_samples))

    @property
    def case(self):
        return self._case

    @property
    def wait_action(self):
        return self.env.wait_action

    def action_index(self, limb, target):
        return self.env.action_index(limb, target)

    def action_masks(self):
        return self.env.action_masks()

    def _scope_info(self, info, native_terminated=False, native_truncated=False, budget_terminal=False):
        return info | {"training_scope": "A", "scope_case": self.case.name,
                       "native_terminated": native_terminated, "native_truncated": native_truncated,
                       "scope_budget_terminal": budget_terminal,
                       "discount_contract": PPO_CONTRACT["discount_contract"]}

    def reset(self, *, seed=None, options=None):
        if options:
            raise ValueError("Reset cannot change the fixed Scope A profile/task; construct a named case")
        observation, info = self.env.reset(seed=seed, options=options)
        return observation, self._scope_info(info)

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        budget_terminal = bool(not terminated and truncated
                               and info.get("termination_reason") in ("ACTION_BUDGET", "TIME_BUDGET"))
        return (observation, reward, bool(terminated or budget_terminal),
                bool(truncated and not budget_terminal),
                self._scope_info(info, terminated, truncated, budget_terminal))


def make_scoped_env(profile_key, task_key="symmetric", *, scope_key="A", max_actions=12,
                    max_time_s=120., record_samples=False):
    """Construct ONLY Scope A. Smaller horizons are diagnostics, not new coverage.

    Scope B exploration may construct BoulderEnv directly with a declared profile;
    this factory never promotes an exploratory morphology to training readiness.
    """
    if not isinstance(scope_key, str) or scope_key not in TRAINING_SCOPES:
        raise ValueError("scope_key must name A or B")
    if scope_key != "A":
        raise ValueError("Scope B is exploratory and not training-ready")
    return BoundedGripEnv(profile_key, task_key, max_actions=max_actions,
                          max_time_s=max_time_s, record_samples=record_samples)


def _validate_gamma(gamma):
    if (isinstance(gamma, bool) or not isinstance(gamma, Real)
            or not math.isfinite(gamma) or not 0 < gamma <= 1):
        raise ValueError("gamma must be finite and in (0, 1]")
    return float(gamma)


def gamma_per_transition(durations, gamma=.99):
    """Ordinary float gamma for EVERY decision; duration is audited, not exponentiated."""
    gamma = _validate_gamma(gamma)
    durations = tuple(durations)
    if any(isinstance(d, bool) or not isinstance(d, Real) or not math.isfinite(d) or d < 0
           for d in durations):
        raise ValueError("durations must be finite nonnegative seconds")
    return tuple(gamma for _ in durations)


def discounted_return(rewards, gamma=.99):
    """Pure analysis of sum_i gamma**i * reward_i; no learner or GAE implementation.

    A goal reward on the third action has weight gamma**2=.9801. Gamma**3=.970299
    is the next-state weight AFTER three transitions, not that goal reward's weight.
    """
    gamma = _validate_gamma(gamma)
    rewards = tuple(rewards)
    if any(isinstance(r, bool) or not isinstance(r, Real) or not math.isfinite(r) for r in rewards):
        raise ValueError("rewards must be finite real numbers")
    return math.fsum(gamma ** i * float(reward) for i, reward in enumerate(rewards))
