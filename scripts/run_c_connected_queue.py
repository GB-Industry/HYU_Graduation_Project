#!/usr/bin/env python3
"""Explicit scratch replications and evidence-gated C connected pilots."""

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import signal
import sys
from tempfile import TemporaryDirectory

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import run_c_transfer_queue as q


ARCHIVE = q.REPO.with_name("boulder_prototype-c-release")
ARCHIVE_QUEUE = Path("outputs/c-release-user/loaded")
ARCHIVE_STAGE = Path("release_loaded/100k")
ARCHIVE_DIGESTS = {
    Path("queue-manifest.json"): "6b21ed4b2c593601c0f073813e608aa84c25be82c61e85c1cb9cb4464ee6251f",
    ARCHIVE_STAGE / "completed.json": "b4972577ab4bf81a1404bf16d422db74976db969b73b923b50cf33a68bb94b01",
    ARCHIVE_STAGE / "train/000001/commits.json": "a8c415d1fadd851efdc07d3990641daf2b1b623e59df65cac58c4441f79f8e45",
}
TARGETS = {"replicate": 32_768, "improved-release": 98_304, "connected-pilot": 32_768, "mixed-connected": 524_288}
RECEIPTS = {"improved-release": "improved-release-readiness.json",
             "connected-pilot": "connected-pilot-readiness.json",
             "mixed-connected": "mixed-connected-readiness.json"}
CONNECTED_PRESET, CONNECTED_LAYOUT = "unified_c_connected_v1", "c_connected_high_step"
RELEASE_FAMILY = "release_loaded"
WORLDS, HORIZON, DEV_WORLDS, CHECKPOINT_EVERY = 256, 32, 24, 5
SAMPLE_SEEDS = (3101, 3102, 3103)
BANKS = ("train", "development")
SOURCE_FILES = ("scripts/train_track_a.py", "scripts/unified_learning_worker.py")
CONNECTED_FILES = ("src/boulder_v1/c_connected_env.py", "src/boulder_v1/c_connected_fixture.py")
RELEASE_FILES = ("src/boulder_v1/c_release_env.py", "src/boulder_v1/c_release_fixture.py")


def digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def label(value):
    return isinstance(value, str) and re.fullmatch(r"[a-z][a-z0-9_-]*", value) is not None


def number(value):
    q.require(type(value) in (float, int) and math.isfinite(value), f"Not a finite physical measurement: {value!r}")
    return value


def strict_json(data):
    def pairs(items):
        out = dict(items)
        q.require(len(out) == len(items), "Duplicate JSON field")
        return out

    def nonfinite(value):
        raise q.QueueError(f"Non-finite JSON constant: {value}")

    return json.loads(data, object_pairs_hook=pairs, parse_constant=nonfinite, parse_float=lambda x: number(float(x)))


def pinned_json(path, root, expected=None):
    q.require(path.is_relative_to(root) and path == path.resolve() and path.is_file(),
              f"Missing or unsafe evidence file: {path}")
    data = path.read_bytes()
    actual = sha256(data).hexdigest()
    q.require(expected is None or actual == expected, f"Evidence digest mismatch: {path}")
    return strict_json(data), actual


def release_archive():
    """Read the immutable anchor; never open its queue/Runner locks or call recovery there."""
    root = ARCHIVE.resolve() / ARCHIVE_QUEUE
    docs = {name: pinned_json(root / name, root, checksum)[0] for name, checksum in ARCHIVE_DIGESTS.items()}
    settings = docs[Path("queue-manifest.json")]
    done = docs[ARCHIVE_STAGE / "completed.json"]
    commits = docs[ARCHIVE_STAGE / "train/000001/commits.json"]
    pin = done["budget"]["checkpoint"]
    cp = Path(pin["path"])
    q.require(commits["checkpoints"] == [pin] and pin["committed_decisions"] == TARGETS["replicate"],
              "Archive does not contain the capped endpoint")
    manifest, _ = pinned_json(cp / "manifest.json", root, pin["manifest_sha256"])
    state = cp / "state.npz"
    q.require(state == state.resolve() and state.is_file() and q.sha(state) == pin["state_sha256"],
              "Archive checkpoint state digest mismatch")
    train_run, _ = pinned_json(cp.parent / "run.json", root, commits["run_sha256"])
    environments = {"train": pinned_json(cp.parent / "environment.json", root, commits["environment_sha256"])[0]}
    for kind in ("feedback", "initial", "frozen"):
        recorded = done[kind]
        folder = Path(recorded["run"])
        for name in ("run", "environment", "result", "evaluation"):
            artifact, _ = pinned_json(folder / f"{name}.json", root, recorded[f"{name}_sha256"])
            if kind == "feedback" and name == "environment":
                environments["development"] = artifact
    native, warp = [pinned_json(Path(p["path"]), ARCHIVE.resolve(), p["sha256"])[0]
                    for p in settings["release_evidence"]]
    credibility = q.Queue.validate_release_evidence(native, warp)
    return dict(seed=settings["seed"], train_config=train_run["config"], learner_config=manifest["config"],
                environments=environments, credibility=credibility,
                implementation={p: train_run["source"]["sha256"][p] for p in RELEASE_FILES},
                pins={str(root / p): h for p, h in ARCHIVE_DIGESTS.items()})


def validate_readiness(receipt, route, implementation):
    """Validate physical measurements, not an operator-provided 'ready' flag."""
    q.require(type(receipt["schema"]) is int and receipt["schema"] == 1 and receipt["route"] == route
              and receipt["backend"] == "warp" and receipt["implementation"] == implementation,
              "Wrong readiness schema, route, backend or implementation")
    for field in ("training_interactions", "optimizer_updates"):
        q.require(q.integer(receipt[field], field) == 0, "Readiness must be zero-update and non-training")
    carrier = receipt["carrier"]
    q.require(carrier["preset"] == CONNECTED_PRESET and carrier["layout"] == CONNECTED_LAYOUT
              and label(carrier["task"]) and label(carrier["family"]) and digest(carrier["model_sha256"])
              and carrier["distribution"] in (("fixed",) if route == "improved-release" else ("fixed", "mixed")),
              "Wrong connected carrier binding")
    for key in ("observation", "action"):
        abi = carrier[key]
        q.require(label(abi["id"]), f"Invalid {key} ABI ID")
        q.integer(abi["size"], f"{key} size", 1)
    q.require(1 <= q.integer(carrier["action"]["active"], "active actions") <= carrier["action"]["size"],
              "Invalid active action count")
    q.require(set(receipt["banks"]) == set(BANKS), "Readiness needs exactly train and development banks")
    seen = set()
    mixed = route == "mixed-connected"
    connected = mixed or route == "connected-pilot"
    for bank in BANKS:
        entry = receipt["banks"][bank]
        cases = entry["cases"]
        ids = [q.integer(case["case_id"], "case ID") for case in cases]
        q.require(2 <= len(ids) <= DEV_WORLDS and len(set(ids)) == len(ids) and not seen.intersection(ids),
                  "Readiness banks need unique, disjoint cases")
        seen.update(ids)
        pairs = set()
        for case in cases:
            q.require(case["admitted"] is True and case["split"] == bank and case["layout"] == CONNECTED_LAYOUT
                      and label(case["family"]), "Unadmitted or out-of-bank readiness case")
            if mixed:
                q.require(label(case["moving_limb"]) and label(case["goal_id"]), "Missing mixed limb/goal labels")
                pairs.add((case["moving_limb"], case["goal_id"]))
        q.require(not mixed or len(pairs) >= 2, "Mixed readiness requires distinct limb/goal pairs in each bank")
        for mode in ("positive", "hold"):
            rows = entry[mode]
            q.require([q.integer(row["case_id"], "episode case ID") for row in rows] == ids,
                      "Readiness episodes must cover each case exactly once and in order")
            for row in rows:
                q.require(row["complete"] is True and q.integer(row["guard_failures"], "guard failures") == 0
                          and q.integer(row["phase_resets"], "phase resets") == 0
                          and row["success"] is (mode == "positive") and row["source_separated"] is (mode == "positive"),
                          "Readiness needs clean continuous positive passes and nondeparting hold controls")
                reference = number(row["full_reference_n"])
                q.require(reference > 0 and number(row["initial_source_n"]) >= .8 * reference,
                          "Readiness must start from a measured loaded source")
                if mode == "hold":
                    q.require(number(row["source_normal_n"]) >= .2 * reference
                              and q.integer(row["source_manifolds"], "source manifolds", 1), "Hold lost source support")
                else:
                    q.require(number(row["separated_dwell_s"]) >= .2 and number(row["source_gap_m"]) > .0002
                              and number(row["source_normal_n"]) == 0
                              and q.integer(row["source_manifolds"], "source manifolds") == 0,
                              "Positive witness lacks physical source departure")
                if connected:
                    load, dwell = number(row["destination_normal_n"]), number(row["destination_dwell_s"])
                    q.require((load >= 82.404 and dwell >= 1.) if mode == "positive" else load == dwell == 0,
                              "Connected witness lacks a loaded destination dwell or clean hold control")
        for positive, hold in zip(entry["positive"], entry["hold"], strict=True):
            q.require(abs(positive["full_reference_n"] - hold["full_reference_n"]) <= .05
                      and abs(positive["initial_source_n"] - hold["initial_source_n"]) <= 2,
                      "Positive and hold did not start from comparable source loads")


def normalized_contract(contracts):
    return dict(contracts, unified_worker={k: v for k, v in contracts["unified_worker"].items()
                                           if k not in ("seed", "nworld", "rollout_horizon")})


def isolated_cli(argv, attempt, run_root, lock_fd, stopping):
    cache = q.REPO / "outputs/c-connected-verification"
    q.require(cache.resolve() == cache, "Compiler cache must remain in this worktree")
    # NVRTC rejects lengthy temporary paths before any simulation runs.
    with TemporaryDirectory(prefix="c-", dir="/tmp/opencode") as scratch:
        env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(q.REPO / "src"), str(q.REPO))),
                   PYTHONDONTWRITEBYTECODE="1", CUDA_CACHE_PATH=scratch, XDG_CACHE_HOME=scratch,
                   TMPDIR=scratch, BOULDER_LOCAL_CACHE_ROOT=str(cache))
        return q.run_cli(argv, attempt, run_root, lock_fd, stopping, env=env)


class ConnectedQueue(q.Queue):
    def __init__(self, args, fd, stopping, *, execute=isolated_cli):
        args.release = args.route == "replicate"
        args.worlds, args.horizon, args.dev_worlds = WORLDS, HORIZON, DEV_WORLDS
        args.sample_seeds, args.checkpoint_every = list(SAMPLE_SEEDS), CHECKPOINT_EVERY
        args.families = [RELEASE_FAMILY]
        super().__init__(args, fd, stopping, execute)
        self.route, self.target = args.route, TARGETS[args.route]
        self.archive = None
        implementation = {p: q.sha(q.REPO / p) for p in SOURCE_FILES}
        if self.release:
            self.archive = release_archive()
            q.require(args.seed != self.archive["seed"], "Replication seed must differ from the archived seed")
            release_code = {p: q.sha(q.REPO / p) for p in RELEASE_FILES}
            q.require(release_code == self.archive["implementation"], "Archived release plant or controller code changed")
            implementation.update(release_code)
            self.family_name, self.task = RELEASE_FAMILY, "release"
            self.settings["archive"] = self.archive["pins"]
        else:
            implementation.update({p: q.sha(q.REPO / p) for p in CONNECTED_FILES})
            path = args.readiness_dir / RECEIPTS[self.route]
            self.receipt, checksum = pinned_json(path, args.readiness_dir)
            validate_readiness(self.receipt, self.route, implementation)
            carrier = self.receipt["carrier"]
            self.preset, self.layout, self.distribution = carrier["preset"], carrier["layout"], carrier["distribution"]
            self.family_name, self.task = carrier["family"], carrier["task"]
            self.settings["physical_readiness"] = dict(path=str(path), sha256=checksum)
        self.settings.update(schema="c-connected-queue-v1", route=self.route, target=self.target,
                             implementation=implementation, preset=self.preset, layout=self.layout,
                             distribution=self.distribution, families=[self.family_name], task=self.task)

    def check_cli(self):
        # No cmd_start/cmd_eval: these helpers only construct/validate configs.
        from scripts import train_track_a as track

        q.require(self.preset in track.PRESETS, f"Track A carrier {self.preset!r} is not registered")
        parser = track.build_parser()
        for kind, bank in (("train", "train"), ("feedback", "train"), ("initial", "development")):
            spec = dict(self.spec(self.family_name, kind, remaining=self.target if kind == "train" else None), bank=bank)
            argv = self.command(spec, self.root, self.args.runtime_s)
            try:
                parsed = parser.parse_args(argv[3:])
            except SystemExit as exc:
                raise q.QueueError("Track A does not accept the pinned route") from exc
            if kind == "train":
                cfg = track.build_worker_config(parsed)
                q.require(cfg["operation"] == "train" and cfg["max_transitions"] == self.target
                          and not cfg.get("checkpoint") and not cfg.get("checkpoint_state_sha256")
                          and not any(k.startswith("stance_bc_") for k in cfg) and "updates" not in cfg,
                          "Carrier preset is not a bounded scratch initializer")
                self.scratch_config = cfg
                self.settings["scratch_config"] = cfg
                if self.archive:
                    expected = dict(self.archive["train_config"], seed=self.args.seed)
                    q.require(cfg == expected, "Scratch configuration differs from the archived protocol")
            else:
                cfg = track._unified_task_config(parsed, track.PRESETS[self.preset].worker)
            self.condition(cfg["whole_body"], spec, kind == "train")
            q.require(cfg["unified_variant"] == "directional-v1", "Carrier is not variant C")
            q.require(track.case_policy_task(cfg["whole_body"]) == self.task,
                      "Track A does not register the carrier as case-tracked")

    @staticmethod
    def bank(spec, train):
        return spec.get("bank", q.Queue.bank(spec, train))

    def condition(self, stance, spec, train):
        super().condition(stance, spec, train)
        q.require(stance.get("task") == self.task, "Worker task differs from pinned carrier")

    def case_condition(self, case, spec, bank):
        return case["split"] == bank and case["layout"] == self.layout and case["admitted"] is True

    def reset_cohort(self, run, spec, train):
        contracts, report, ids = super().reset_cohort(run, spec, train)
        bank = self.bank(spec, train)
        if self.archive:
            expected = self.archive["environments"][bank]
            q.require(normalized_contract(contracts) == normalized_contract(expected["contracts"])
                      and contracts["unified_worker"]["model_sha256"] == self.archive["credibility"]["model_sha256"],
                      "Live release contract differs from the archive")
            archived = expected["preparation"]["curriculum_report"]["cases"]
            q.require(len(ids) == 2 and report["initial_lane_cases"] == [ids[(i + self.args.seed % 2) % 2]
                                                          for i in range(len(report["initial_lane_cases"]))],
                      "Release reset lane ordering differs from the seed-parity recipe")
        else:
            carrier = self.receipt["carrier"]
            q.require(contracts["unified_worker"]["model_sha256"] == carrier["model_sha256"]
                      and all(contracts[abi].get(k) == v for abi in ("action", "observation")
                              for k, v in carrier[abi].items()), "Live carrier model or ABI differs from readiness")
            archived = self.receipt["banks"][bank]["cases"]
        q.require(q.same_cases(report["cases"], archived) and set(report["initial_lane_cases"]) == set(ids),
                  f"Live {bank} cohort differs from pinned evidence")
        return contracts, report, ids

    def worker_run(self, attempt, spec):
        recorded = q.read(attempt / "attempt.json")["argv"]
        expected = self.command(spec, attempt / "cli", self.args.runtime_s)
        at = expected.index("--runtime-s") + 1
        q.require(recorded[:at] == expected[:at] and recorded[at + 1:] == expected[at + 1:]
                  and len(recorded) == len(expected) and math.isfinite(float(recorded[at])) and float(recorded[at]) > 0,
                  f"Attempt command changed: {attempt}")
        run = super().worker_run(attempt, spec)
        if run and spec["kind"] == "train" and spec["source"] is None:
            config = q.read(run / "run.json")["config"]
            q.require(config == self.scratch_config, "Recorded scratch configuration differs from the pinned protocol")
        return run

    def checkpoints(self, run, spec):
        pins, best = super().checkpoints(run, spec)
        if self.archive:
            for pin in pins:
                q.require(q.read(Path(pin["path"]) / "manifest.json")["config"] == self.archive["learner_config"],
                          "Learner settings differ from the archived protocol")
        return pins, best

    def launch(self, stage, spec):
        pin = spec["source"]
        if pin:
            path = Path(pin["path"])
            q.require(path.is_relative_to(self.root) and path == path.resolve()
                      and q.sha(path / "state.npz") == pin["state_sha256"]
                      and q.sha(path / "manifest.json") == pin["manifest_sha256"], "Launch checkpoint pin changed")
        super().launch(stage, spec)

    def run(self):
        q.seal(self.root / "queue-manifest.json", self.settings)
        family = self.family_name
        feedback = {}
        for bank in BANKS:
            if self.stopping():
                return 130
            spec = dict(self.spec(family, "feedback"), bank=bank)
            feedback[bank], cohort = self.eval_stage(self.root / f"feedback-{bank}", spec)
            if feedback[bank] is None:
                return 130
            rows = feedback[bank]["scores"]["positive"]["by_case"].values()
            passes = [row["success"] > 0 and (self.release or row["guard_failures"] == 0) for row in rows]
            # The archived loaded pilot is unresolved, not qualified on every case.
            q.require((any if self.release else all)(passes), f"{bank} feedback did not meet the route readiness gate")
        initial, _ = self.eval_stage(self.root / "initial", self.spec(family, "initial"), cohort)
        if initial is None or self.stopping():
            return 130
        if self.args.readiness_only:
            self.event("readiness_complete", route=self.route, seed=self.args.seed, feedback=feedback, initial=initial)
            return 0
        plan = dict(target_decisions=self.target, source=None, seed=self.args.seed, route=self.route)
        q.seal(self.root / "plan.json", plan)
        pin = self.train_stage(self.root / "train", family, None, self.target, launch=True)
        committed = pin["committed_decisions"] if pin else 0
        budget = dict(plan, committed_decisions=committed, remaining_decisions=self.target - committed, checkpoint=pin)
        q.publish(self.root / "budget.json", budget)
        if committed != self.target:
            q.require(not (self.root / "completed.json").exists(), "Completed endpoint has missing commits")
            self.event("budget_incomplete", **budget)
            return 130 if self.stopping() else 1
        frozen, _ = self.eval_stage(self.root / "frozen-dev", self.spec(family, "frozen", pin), cohort)
        if frozen is None:
            return 130
        comparison = self.promotion(initial, frozen)
        comparison.pop("eligible")  # No development score schedules or qualifies any downstream route.
        q.seal(self.root / "completed.json", dict(budget=budget, feedback=feedback, initial=initial,
               frozen=frozen, development_comparison=comparison, scope="descriptive_development_not_qualification"))
        self.event("completed", **budget, development_comparison=comparison)
        return 130 if self.stopping() else 0


def protect_root(root, readiness):
    for protected in (ARCHIVE.resolve(), readiness.resolve()):
        q.require(not (root.is_relative_to(protected) or protected.is_relative_to(root)),
                  f"Queue output overlaps read-only inputs: {protected}")
    if root.exists():
        q.require(root.is_dir(), f"Queue output is not a directory: {root}")
        for directory, dirs, files in os.walk(root):
            for name in dirs + files:
                path = Path(directory) / name
                q.require(not path.is_symlink() and (path.is_dir() or (path.is_file() and path.stat().st_nlink == 1)),
                          f"Unsafe queue artifact: {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route", choices=TARGETS, default="replicate")
    parser.add_argument("--seed", type=int, required=True, help="One explicit training/initial-policy/reset seed")
    parser.add_argument("--queue-root", required=True, type=lambda p: Path(p).resolve(), help="Output parent")
    parser.add_argument("--readiness-dir", type=lambda p: Path(p).resolve(),
                        default=q.REPO / "outputs/c-connected-readiness")
    parser.add_argument("--runtime-s", type=float, default=1800, help="Per-job wall-clock cap")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--run", action="store_true", help="Permit training for just the selected route and seed")
    modes.add_argument("--readiness-only", action="store_true", help="Run only zero-update feedback and baseline")
    args = parser.parse_args(argv)
    if not (0 <= args.seed < 2**32 and math.isfinite(args.runtime_s) and args.runtime_s > 0):
        parser.error("Expected a uint32 seed and positive finite runtime")
    args.queue_root = args.queue_root / args.route / f"seed-{args.seed}"
    stop = False

    def stopping():
        return stop or (args.queue_root / "STOP").exists()

    def handle(_sig, _frame):
        nonlocal stop
        stop = True

    handlers = {sig: signal.signal(sig, handle) for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGUSR1)}
    try:
        q.require(args.queue_root == args.queue_root.resolve(), "Queue path contains a symlink")
        protect_root(args.queue_root, args.readiness_dir)
        queue = ConnectedQueue(args, None, stopping)
        queue.check_cli()
        if not (args.run or args.readiness_only):
            manifest = args.queue_root / "queue-manifest.json"
            q.require(not manifest.exists() or q.read(manifest) == queue.settings, "Pinned queue settings changed")
            print(json.dumps(dict(queue.settings, status="static_preflight_only", wrote_outputs=False)))
            return 0
        args.queue_root.mkdir(parents=True, exist_ok=True)
        with q.lock(args.queue_root / ".queue.lock") as queue.lock_fd:
            result = queue.run()
            if result == 130:
                queue.event("stopped", route=args.route, seed=args.seed)
            return result
    except (q.QueueError, ValueError, OSError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        print(f"C connected queue blocked: {exc}", file=sys.stderr)
        return 1
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    sys.exit(main())
