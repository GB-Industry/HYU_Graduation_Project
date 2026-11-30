"""Versioned reset banks and frozen-evidence promotion for motor reaches."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path


DISTANCES = {1: (.0041, .0041), 2: (.015, .035), 3: (.040, .080)}
DIRECTIONS = ("normal", "left", "right", "up", "down")
DEV_LAYOUTS = ("compact_anchor", "wide")
EXPOSED_HOLDOUTS = ("asymmetric_high_step",)
BANK_SIZE = 3


def _number(value, name, lo, hi):
    if type(value) not in (int, float) or not math.isfinite(value) or not lo <= value <= hi:
        raise ValueError(f"{name} must be finite and inside [{lo}, {hi}]")
    return float(value)


@dataclass(frozen=True)
class ReachConfig:
    stage: int
    distance_m: tuple[float, float]
    direction: str
    orientation_deg: float
    mode: str
    replay_fraction: float
    response: str

    @classmethod
    def parse(cls, raw, *, variant, layout, moving):
        allowed = {"stage", "distance_m", "direction", "orientation_deg", "mode",
                   "replay_fraction", "promotion_report", "response"}
        if not isinstance(raw, dict) or raw.keys() - allowed:
            raise ValueError("Unknown progressive reach configuration")
        stage, mode = raw.get("stage", 1), raw.get("mode", "fixed")
        if type(stage) is not int or stage not in DISTANCES:
            raise ValueError("Reach stages are 1-3; use unified_attach for 0. Release stage 4 is not trainable.")
        if mode not in ("fixed", "progressive"):
            raise ValueError("Reach mode must be fixed or progressive")
        response = raw.get("response", "servo-v1")
        if response not in ("servo-v1", "micro-v2", "micro-v3"):
            raise ValueError("Unknown reach response")
        if layout not in DEV_LAYOUTS:
            raise ValueError("Progressive reach is restricted to compact/wide development layouts")
        direction = raw.get("direction", "normal")
        if direction not in DIRECTIONS:
            raise ValueError(f"Reach direction must be one of {DIRECTIONS}")
        orientation = _number(raw.get("orientation_deg", 0.), "initial palm tilt (deg)", -35., 35.)
        distance = raw.get("distance_m", DISTANCES[stage])
        if not isinstance(distance, (list, tuple)) or len(distance) != 2:
            raise ValueError("distance_m requires a lower and upper bound")
        lo, hi = (_number(x, "start clearance (m)", .002, .10) for x in distance)
        if hi < lo:
            raise ValueError("Start clearance bounds are reversed")
        fraction = _number(raw.get("replay_fraction", .25 if mode == "progressive" else 0.),
                           "replay fraction", 0., .5)
        report = raw.get("promotion_report")
        if mode == "fixed" and (fraction or report is not None):
            raise ValueError("Replay and promotion reports require progressive mode")
        if mode == "progressive" and stage > 1:
            if report is None:
                raise ValueError("Progressive promotion requires frozen evidence for the preceding stage")
            _validate_promotion(report, stage - 1, variant, moving)
        elif report is not None:
            raise ValueError("Promotion reports are only used to advance beyond stage 1")
        return cls(stage, (lo, hi), direction, orientation, mode, fraction, response)

    def as_dict(self):
        out = dict(stage=self.stage, distance_m=list(self.distance_m), direction=self.direction,
                   orientation_deg=self.orientation_deg, mode=self.mode, replay_fraction=self.replay_fraction)
        if self.response != "servo-v1":
            out["response"] = self.response
        return out

    def cases(self, nworld):
        """Assign deterministic, stratified case IDs; never interpolate between admitted poses."""
        n_replay = round(nworld * self.replay_fraction) if self.stage > 1 else 0
        lo, hi = self.distance_m
        count = nworld - n_replay
        bins = min(count, BANK_SIZE) if lo != hi else 1
        distances = [lo] if bins == 1 and lo == hi else [(lo + hi) / 2] if bins == 1 else [
            lo + i * (hi - lo) / (bins - 1) for i in range(bins)]
        cases = [(self.stage, d, self.direction, self.orientation_deg) for d in distances]
        ids = [i % bins for i in range(count)]
        if n_replay:
            cases.append((self.stage - 1, DISTANCES[self.stage - 1][0], "normal", 0.))
            ids.extend([len(cases) - 1] * n_replay)
        return cases, ids


def _validate_promotion(path, previous, variant, moving):
    """An explicit offline receipt, not an implicit advance from PPO returns."""
    evidence = json.loads(Path(path).read_text())
    if (evidence.get("schema") != "frozen-reach-promotion-v1" or evidence.get("stage") != previous
            or evidence.get("variant") != variant or evidence.get("moving") != moving):
        raise ValueError("Promotion evidence does not match this body, limb and preceding stage")
    rows = evidence.get("layouts", {})
    for name in DEV_LAYOUTS:
        row = rows.get(name, {})
        n = row.get("episodes")
        stable = row.get("mean_stabilized")
        valid = row.get("physically_valid")
        failures = row.get("failure_counts")
        if (type(n) is not int or n < 16 or type(stable) is not int or not .60*n <= stable <= n
                or type(valid) is not int or not max(stable, .90*n) <= valid <= n
                or not isinstance(failures, dict) or not failures
                or any(type(v) is not int or v < 0 for v in failures.values())
                or sum(failures.values()) != n - stable):
            raise ValueError(f"Insufficient frozen promotion evidence for {name}")
