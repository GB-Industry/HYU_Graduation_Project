"""Version-2 adaptive-strategy evidence, not a new physics or policy producer.

execute_episode returns source, initial_observation, traces, episode and one final
quality summary (separate source/actions). Each trace extends the unchanged pilot
row with raw `observation`, `actor_observation`, mask, compact info augmented with
owner fatigue/readiness, and strictly post-execution metadata.
choose_action(obs, rawmask, env, zero_based_index) returns
one integer; learned-policy adapters must forward ONLY obs/mask to their actor.
Witness callers use max_requests=3, stop_on_rejection=True. StopIteration from a
chooser means recipe exhaustion, never native termination. output is an optional
NEW JSON file with an existing parent, not a PilotEnv JSONL directory.

The nominal transforms are declared actor-sensor interventions, NOT healthy-state
repairs or certified native counterfactuals. Profile-only is intentionally partial:
dynamic capacity channels remain. Even the bundle leaves indirect profile cues
(qvel, reference, warmstart, etc.) intact; neither is globally profile-blind.
Historical artifact validators and stored producer files are not rewritten.
"""
from __future__ import annotations

from numbers import Integral
from pathlib import Path

import numpy as np

from scripts.evaluation_support import DeclaredEvaluationEnv, EvaluationCase
from scripts.evaluate_profile_learning import post_execution_metadata
from scripts.evaluate_ppo_pilot import value_sha
from scripts.ppo_pilot_support import evidence_value, write_json
from scripts.probe_profile_policy import BINARY_KEYS, HOLD_IDS, SHAPES, observation_sha


SCHEMA_VERSION = 2

ROUTES = {
    "A": [["RIGHT_HAND", "reach_target"], ["LEFT_FOOT", "foot_target"],
          ["LEFT_HAND", "left_reach_target"]],
    "B": [["LEFT_HAND", "left_reach_target"], ["RIGHT_FOOT", "right_foot_target"],
          ["RIGHT_HAND", "reach_target"]],
    "C": [["RIGHT_HAND", "reach_target"], ["LEFT_HAND", "left_reach_target"],
          ["LEFT_FOOT", "foot_target"]],
    "D": [["LEFT_HAND", "left_reach_target"], ["RIGHT_HAND", "reach_target"],
          ["RIGHT_FOOT", "right_foot_target"]],
}


def _copy_observation(observation):
    if not isinstance(observation, dict) or set(observation) != set(SHAPES):
        raise ValueError("Only original schema-2 observation fields are allowed")
    for key, shape in SHAPES.items():
        array = observation[key]
        if (not isinstance(array, np.ndarray) or array.shape != shape
                or array.dtype != np.dtype(np.int8 if key in BINARY_KEYS else np.float32)
                or not np.isfinite(array).all()
                or key in BINARY_KEYS and not np.isin(array, (0, 1)).all()):
            raise ValueError(f"Invalid original observation field: {key}")
    return {key: array.copy() for key, array in observation.items()}


def profile_only_nominal(observation):
    """Partial ablation: nominal grip/rates only; all hand sensors stay observed."""
    changed = _copy_observation(observation)
    changed["profile"][11:14] = [.425, .5, .5]
    return changed


def capability_bundle_nominal(observation):
    """Nominal stamina/load/capacity sensors, preserving active and valid flags.

    Attached capacity is 425 * observed held quality, load is 42.2 N. Inactive
    hands get zero load/capacity/utilization, not the native profile fallback.
    Stamina is one for either active state. No physical feasibility is inferred.
    """
    changed = profile_only_nominal(observation)
    hands, contacts, holds = changed["hands"], observation["contacts"], observation["holds"]
    if not np.isin(hands[:, 4:6], (0, 1)).all():
        raise ValueError("Hand active/valid flags must be binary")
    hands[:, 0] = 1.
    hands[:, 1:4] = 0.
    for index in range(2):
        if not hands[index, 4]:
            continue
        contact = contacts[index]
        if contact.sum() != 1 or contact[-1]:
            raise ValueError("Active hand requires one observed canonical held contact")
        held = int(contact.argmax())
        quality = float(holds[held, 7])
        if holds[held, 9] != 1 or not 0 < quality <= 1:
            raise ValueError("Active hand requires a GRASP hold with positive quality")
        hands[index, 1:4] = [42.2 / 425., quality, 42.2 / (425. * quality)]
    return changed


def quality_only_route(observation):
    """Source-only A/B control using canonical observed hand-quality columns.

    Check both held source and own target columns rather than guessing sides
    from geometry. Choose B iff right quality < left quality, ties choose A.
    Call once after source reset and script that route; this is not an oracle or
    a claim that the remaining observation is globally profile-blind.
    """
    obs = _copy_observation(observation)
    qualities = []
    for index, (source, target) in enumerate((("left_hand", "left_reach_target"),
                                              ("right_hand", "reach_target"))):
        contact = obs["contacts"][index]
        if (contact.sum() != 1 or contact[HOLD_IDS.index(source)] != 1
                or not (obs["hands"][index, 4:6] == 1).all()):
            raise ValueError("Quality-only route requires the actual valid source hands")
        columns = obs["holds"][[HOLD_IDS.index(source), HOLD_IDS.index(target)]]
        if (not (columns[:, 9] == 1).all() or not (columns[:, 7] > 0).all()
                or not (columns[:, 7] <= 1).all() or columns[0, 7] != columns[1, 7]):
            raise ValueError("Source/target hand quality columns disagree")
        qualities.append(float(columns[0, 7]))
    return "B" if qualities[1] < qualities[0] else "A"


def classify_route(actions):
    """Classify labels or trace rows without treating rejected requests as moves.

    exact_route includes every request, so WAIT/retries prevent an exact match.
    successful_transfer_order is available only for trace rows with explicit
    transfer_success; prefix_routes includes the empty prefix (all four routes).
    A prefix/subset is evidence of order only, never a goal or optimality claim.
    """
    actions = list(actions)
    rows = all(isinstance(action, dict) for action in actions)
    if not rows and not all(isinstance(action, str) for action in actions):
        raise TypeError("Use action labels or trace dictionaries, not a mixture")
    labels = [action["action_label"] for action in actions] if rows else actions
    routes = {name: [f"{limb}:{target}" for limb, target in route] for name, route in ROUTES.items()}
    available = rows and all(type(action.get("transfer_success")) is bool for action in actions)
    successful = [action["action_label"] for action in actions
                  if action["transfer_success"] and action["action_label"] != "WAIT"] if available else None
    return {
        "exact_route": next((name for name, route in routes.items() if labels == route), None),
        "successful_transfer_order": successful,
        "successful_transfer_route": next((name for name, route in routes.items() if successful == route), None),
        "prefix_routes": [name for name, route in routes.items()
                          if successful is not None and successful == route[:len(successful)]],
        "requested_prefix_routes": [name for name, route in routes.items() if labels == route[:len(labels)]],
        "wait_count": labels.count("WAIT"),
        "rejected_actions": [action["action_label"] for action in actions
                             if action.get("preexecution_rejection")] if rows else None,
        "outcomes_available": available,
    }


def physical_quality(quality):
    """Small physical readout; retain producer epochs, sums and missingness."""
    result = {}
    for phase in ("source", "actions"):
        bucket = quality[phase]
        work = {}
        for name in ("work_positive_J", "work_negative_J", "work_absolute_J"):
            metric = bucket["metrics"][name]
            total = metric["sum"]
            work[name] = None if total is None else float(np.asarray(total, dtype=float).sum())
        result[phase] = {"native_intervals": bucket["native_intervals"],
            "work": work,
            "hand_margins_N": {epoch: {limb: hand["margin_N"] for limb, hand in hands.items()}
                               for epoch, hands in bucket["hands"].items()},
            "owner_readiness": bucket["owner_readiness"],
            "completion_readiness": bucket["completion_readiness"]}
    return evidence_value(result)


def execute_episode(case: dict, choose_action: callable, *, output=None, seed=9301,
                    timestep=.002, transform=None, stop_on_rejection=False,
                    max_requests=12, label=None):
    """Execute one fresh audited episode; exceptions fail closed, never replay.

    Local stops live in stop_reason. Native terminated/truncated/reason and the
    original pilot row/fall classification are never fabricated or retuned.
    Probabilities belong to an invoking policy adapter, not this integer API.
    """
    if not isinstance(case, dict):
        raise TypeError("case must be a declaration dictionary")
    declared = EvaluationCase.from_dict({"scope": "held_out", **case})
    if isinstance(timestep, bool) or not isinstance(timestep, (int, float)) or timestep not in (.002, .001):
        raise ValueError("Declared timestep must be .002 or .001 seconds")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if isinstance(max_requests, bool) or not isinstance(max_requests, Integral) or not 1 <= max_requests <= 12:
        raise ValueError("max_requests must be an integer in [1, 12]")
    if not callable(choose_action) or transform is not None and not callable(transform):
        raise TypeError("choose_action and optional transform must be callable")
    if not isinstance(stop_on_rejection, bool) or label is not None and not isinstance(label, str):
        raise TypeError("stop_on_rejection must be bool and label must be str or None")
    if output is not None:
        output = Path(output).absolute()
        active = Path(__file__).resolve().parents[1]
        if (output.resolve() != output or not output.is_relative_to(active / "outputs")
                or not output.parent.is_dir() or output.suffix != ".json"):
            raise ValueError("Output must be a canonical JSON path under active outputs with an existing parent")
        if output.exists():
            raise FileExistsError(output)
    env = DeclaredEvaluationEnv(declared, meter=True, timestep=timestep)
    traces = []
    try:
        observation, reset_info = env.reset(seed=int(seed))
        source = {key: value for key, value in reset_info["pilot"].items() if key != "quality"}
        expected_source = round(2. / timestep)
        if (source["source_native_steps"] != expected_source
                or source["initial"]["contacts_valid"] is not True
                or source["initial"]["contact_measurement_valid"] is not True):
            raise RuntimeError("Unverified two-second native source")
        source_quality = reset_info["quality"]
        if (not source_quality["enabled"] or not source_quality["available"]
                or source_quality["timestep_s"] != timestep
                or source_quality["source"]["native_intervals"] != expected_source
                or source_quality["source"]["fatigue_updates"] != expected_source
                or not np.isclose(source_quality["source"]["duration_s"], 2., rtol=0., atol=1e-8)
                or source_quality["actions"]["native_intervals"] != 0
                or source_quality["actions"]["fatigue_updates"] != 0):
            raise RuntimeError("Unverified source quality before actor dispatch")
        initial = evidence_value(_copy_observation(observation))
        terminated = truncated = False
        info, stop = reset_info, "max_requests"
        for decision in range(int(max_requests)):
            raw_hash = observation_sha(observation)
            raw = _copy_observation(observation)
            mask = np.asarray(env.action_masks()).copy()
            if (mask.shape != SHAPES["action_mask"] or not np.isin(mask, (0, 1)).all()
                    or not mask.any() or not np.array_equal(raw["action_mask"], mask)
                    or raw["observation_valid"][0] != 1 or not env.observation_space.contains(raw)):
                raise RuntimeError("Invalid original observation/structural mask")
            actor = raw if transform is None else transform(_copy_observation(raw))
            actor = _copy_observation(actor)
            if (observation_sha(observation) != raw_hash
                    or any(actor[key].tobytes() != raw[key].tobytes()
                           for key in SHAPES if key not in ("profile", "hands"))
                    or actor["profile"][:11].tobytes() != raw["profile"][:11].tobytes()
                    or actor["hands"][:, 4:6].tobytes() != raw["hands"][:, 4:6].tobytes()):
                raise RuntimeError("Transform changed frozen native observation fields")
            if (not env.observation_space.contains(actor) or not np.array_equal(actor["action_mask"], mask)
                    or not np.array_equal(actor["observation_valid"], raw["observation_valid"])):
                raise RuntimeError("Invalid transformed actor observation/mask/validity")
            raw_payload, actor_payload = evidence_value(raw), evidence_value(actor)
            actor_hash = observation_sha(actor)
            chooser_mask = mask.copy()
            try:
                action = choose_action(actor, chooser_mask, env, decision)
            except StopIteration:
                stop = "recipe_exhausted"
                break
            finally:
                if (observation_sha(observation) != raw_hash or observation_sha(actor) != actor_hash
                        or not np.array_equal(chooser_mask, mask)):
                    raise RuntimeError("Chooser/transform mutated observation or raw mask")
            if isinstance(action, (bool, np.bool_)) or not isinstance(action, Integral):
                raise TypeError("choose_action must return one integer action")
            action = int(action)
            observation, _, terminated, truncated, info = env.step(action)
            base = env.env.unwrapped
            row = {key: value for key, value in info["pilot"].items() if key != "quality"}
            if row["action_index"] != action or (row["terminated"], row["truncated"]) != (terminated, truncated):
                raise RuntimeError("Pilot dispatch/terminal evidence mismatch")
            # The historical compact transport omits these already-owned values.
            info_metadata = {key: value for key, value in info.items()
                             if key not in ("quality", "pilot", "pilot_episode", "episode")}
            info_metadata.update(fatigue_enabled=bool(base.manager.fatigue_enabled),
                                 fatigue=row["after"]["fatigue"], readiness=evidence_value(base._readiness))
            if not info_metadata["fatigue_enabled"]:
                raise RuntimeError("Declared evaluation requires enabled owner fatigue")
            metadata = post_execution_metadata(env, row)
            selection = base.last_selection
            metadata["selected_candidate"] = None if selection is None else {
                key: evidence_value(getattr(selection, key)) for key in
                ("feasible", "selected_index", "selected_name", "classification", "reason")}
            row.update(observation=raw_payload, actor_observation=actor_payload,
                observation_sha256=value_sha(raw_payload), raw_observation_bytes_sha256=raw_hash,
                actor_observation_sha256=value_sha(actor_payload), mask=mask.astype(bool).tolist(),
                transfer_success=bool(info.get("transfer_success")), post_execution=metadata,
                info=evidence_value(info_metadata))
            traces.append(row)
            if terminated or truncated:
                stop = "native_terminal"
                break
            if stop_on_rejection and info["status"] != "SUCCESS":
                stop = "first_non_success"
                break
        quality = evidence_value(env.quality)
        if not quality["enabled"] or not quality["available"] or quality["timestep_s"] != timestep:
            raise RuntimeError("Native quality unavailable or wrong timestep")
        for phase, expected in (("source", expected_source),
                                ("actions", sum(row["native_intervals"] for row in traces))):
            bucket = quality[phase]
            if (bucket["native_intervals"] != expected or bucket["fatigue_updates"] != expected
                    or not np.isclose(bucket["duration_s"], expected * timestep, rtol=0., atol=1e-8)):
                raise RuntimeError(f"Quality/pilot interval mismatch: {phase}")
        last = traces[-1] if traces else None
        episode = {key: value for key, value in info.get("pilot_episode", {}).items() if key != "quality"}
        if not episode:
            episode = {"evidence_valid": True, "action_count": len(traces),
                "action_labels": [row["action_label"] for row in traces],
                "return": sum(row["reward"] for row in traces),
                "goal_reached": bool(info.get("goal_reached")),
                "physical_failure": any(row["physical_failure"] for row in traces),
                "large_fall": any(row["large_fall"] for row in traces),
                "source_native_intervals": expected_source, "source_duration_s": 2.,
                "native_intervals": sum(row["native_intervals"] for row in traces),
                "native_duration_s": sum(row["action_duration_s"] for row in traces),
                "fatigue_updates": expected_source + sum(row["native_intervals"] for row in traces),
                "rejections": sum(row["preexecution_rejection"] and not row["invalid_action"] for row in traces),
                "invalid_actions": sum(row["invalid_action"] for row in traces),
                "contact_invalid_decisions": sum(row["contact_invalid"] for row in traces),
                "initial": source["initial"], "final": last["after"] if last else source["initial"],
                "termination_reason": info.get("termination_reason")}
        episode.update(native_terminal=bool(terminated or truncated), terminated=bool(terminated),
                       truncated=bool(truncated))
        record = evidence_value({"schema_version": SCHEMA_VERSION, "producer": "adaptive_strategy_v2",
            "case": declared, "label": label, "seed": int(seed), "timestep_s": timestep,
            "max_requests": int(max_requests), "stop_on_rejection": stop_on_rejection,
            "transform": None if transform is None else getattr(transform, "__name__", type(transform).__name__),
            "complete": True, "source_valid": True, "stop_reason": stop,
            "source": source, "initial_observation": initial,
            "initial_observation_sha256": value_sha(initial), "traces": traces,
            "episode": episode, "quality": quality, "physical_quality": physical_quality(quality),
            "route": classify_route(traces), "native_replayed": False})
    finally:
        env.close()
    record["payload_sha256"] = value_sha(record)
    if output is not None:
        write_json(output, record, exclusive=True)
    return record
