#!/usr/bin/env python3
"""Independent Stage2 weight-shifting account; no backend or worker imports.

Reuse REST/Stage1 supervision and receipt schemas. Only proven dispatch imports
stage2_worker; every normalized task/layout knob is source-bound in the request.
The multilayout contract supplies requirements, never execution authority.
"""
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from scripts import rest_campaign as rest

stage = rest.stage
AUTH_ID = "macro2-weight-shift-stage2-v1"
AUTH = ROOT / "configs/macro2_weight_shift_stage2_authorization_v1.json"
RUNS = ROOT / "outputs/macro2-weight-shift-stage2-v1"
SCRIPT = Path(__file__).resolve()
CONTRACT = ROOT / "configs/macro2_stage2_multilayout_contract_v1.json"
MODES = stage.MODES
OPERATIONS = dict(author="pose_opt", export="pose_opt", validate="gpu_validate", train="gpu_train",
    evaluate="gpu_eval", native="native_qual", select="pose_opt", video="video_export")
PHASES = ("anchor", "layout_family", "qualified_randomization", "validation", "test")


class Supervisor(rest.Supervisor):
    """Prospective lock mitigation, not a proven incident root cause.

    Releasing get()'s read lock before validation does not authorize resumption
    of any stopped account; inherited STOP/halt enforcement remains unchanged.
    """
    authorization_id = AUTH_ID
    canonical_authorization = AUTH
    canonical_directory = RUNS
    worker_script = SCRIPT
    worker_module = "scripts.stage2_worker"

    def get(self, identity):
        with self.db(write=False) as db:
            row = db.execute("SELECT payload FROM jobs WHERE id=?", (identity,)).fetchone()
        if row is None:
            raise ValueError("Unknown Stage1 job")
        try:
            try:
                return self._validate_job(json.loads(row[0]))
            except (KeyError, TypeError, ValueError) as exc:
                raise stage.HardViolation("Malformed persisted Stage1 job") from exc
        except (stage.HardViolation, stage.sqlite3.Error, OSError) as exc:
            try:
                stage.persist_stop(self.directory, "Stage1 accounting/integrity failure: " + str(exc))
            except Exception:
                pass
            raise

    def validate_config(self, config):
        if not isinstance(config, dict):
            raise ValueError("Require a Stage2 config object")
        mode = config.get("mode", "pose_opt")
        defaults = dict(operation=next((op for op, bound in OPERATIONS.items() if bound == mode), "author"),
            layout_id="anchor15", target_foot="LEFT_FOOT", phase="anchor", repeats=1,
            lateral_m=0., clearance_m=0., support_fraction=1.)
        c = super().validate_config(dict(fixture="symmetric_slope15") |
            {k: v for k, v in config.items() if k not in defaults})
        c.update(defaults | {k: v for k, v in config.items() if k in defaults})
        if (not isinstance(c["operation"], str) or c["operation"] not in OPERATIONS
                or OPERATIONS[c["operation"]] != c["mode"]):
            raise ValueError("Stage2 operation/mode mismatch")
        regions = stage.read_json(CONTRACT)["candidate_regions"]
        if not isinstance(c["layout_id"], str) or c["layout_id"] not in tuple(r["id"] for r in regions):
            raise ValueError("Unknown declared Stage2 layout region")
        if not isinstance(c["target_foot"], str) or c["target_foot"] not in ("LEFT_FOOT", "RIGHT_FOOT"):
            raise ValueError("Unknown Stage2 target foot")
        if not isinstance(c["phase"], str) or c["phase"] not in PHASES:
            raise ValueError("Unknown Stage2 phase")
        if type(c["repeats"]) is not int or not 1 <= c["repeats"] <= 32:
            raise ValueError("Invalid Stage2 repeats")
        for key, lo, hi in (("lateral_m", -.18, .18), ("clearance_m", 0., .02), ("support_fraction", 0., 1.)):
            if type(c[key]) is not float or not math.isfinite(c[key]) or not lo <= c[key] <= hi:
                raise ValueError("Invalid Stage2 knob: " + key)
        if c["fixture"] != "symmetric_slope15":
            raise ValueError("Stage2 requires the symmetric_slope15 foundation")
        return c

    def quota(self, c):
        quota = super().quota(c)
        if c["mode"] == "gpu_eval":
            quota["policy_decisions"] = 4 * 2 * c["repeats"] * c["decisions"] * c["nworld"]
        elif c["mode"] == "gpu_validate":
            # Qualification may sweep a bounded 32-pass action-authority grid.
            quota["policy_decisions"] = 32 * c["decisions"] * c["nworld"]
        return quota


def main(argv=None):
    return stage.main(argv, supervisor_type=Supervisor)


if __name__ == "__main__":
    raise SystemExit(main())
