#!/usr/bin/env python3
"""Explicit scratch replications and evidence-gated C connected pilots.

Release replication intentionally uses the archive's historical whole-pipeline
protocol, including adaptive observation statistics; it is not a PPO-only
comparison. Old archives stay read-only. Use a fresh queue root for schema 2.
Connected/improved routes need newly collected schema-2 core evidence and a
live core worker with corrected telemetry; the 524288-decision route is disabled.
"""

import argparse
import json
import math
import os
from pathlib import Path
import signal
import sys
from tempfile import TemporaryDirectory

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import c_connected_evidence as e, run_c_transfer_queue as q, seal_c_connected_readiness as sealer


ARCHIVE = q.REPO.with_name("boulder_prototype-c-release")
ARCHIVE_QUEUE = Path("outputs/c-release-user/loaded")
ARCHIVE_STAGE = Path("release_loaded/100k")
ARCHIVE_DIGESTS = {
    Path("queue-manifest.json"): "6b21ed4b2c593601c0f073813e608aa84c25be82c61e85c1cb9cb4464ee6251f",
    ARCHIVE_STAGE / "completed.json": "b4972577ab4bf81a1404bf16d422db74976db969b73b923b50cf33a68bb94b01",
    ARCHIVE_STAGE / "train/000001/commits.json": "a8c415d1fadd851efdc07d3990641daf2b1b623e59df65cac58c4441f79f8e45",
}
TARGETS = e.TARGETS
RECEIPTS = {route: f"{route}-readiness.json" for route in e.FAMILIES}
CONNECTED_PRESET, CONNECTED_LAYOUT = e.CONNECTED_PRESET, e.CONNECTED_LAYOUT
RELEASE_FAMILY = "release_loaded"
WORLDS, HORIZON, DEV_WORLDS, CHECKPOINT_EVERY = 256, 32, 24, 5
SAMPLE_SEEDS = (3101, 3102, 3103)
BANKS = e.BANKS
RELEASE_FILES = ("src/boulder_v1/c_release_env.py", "src/boulder_v1/c_release_fixture.py")


def _relocate_archive_path(raw_path, archive_root):
    path = Path(raw_path)
    if path.is_relative_to(archive_root):
        return path
    parts = path.parts
    for idx, part in enumerate(parts[:-1]):
        if part == "outputs" and parts[idx + 1].startswith("c-release-"):
            return archive_root.joinpath(*parts[idx:])
    q.require(False, f"Cannot relocate archived release path outside outputs/c-release-*: {raw_path}")


def release_archive(archive_root=None):
    """Read the immutable anchor; never open its queue/Runner locks or call recovery there."""
    base = (ARCHIVE if archive_root is None else Path(archive_root)).resolve()
    root = base / ARCHIVE_QUEUE
    docs = {name: e.pinned_json(root / name, root, checksum)[0] for name, checksum in ARCHIVE_DIGESTS.items()}
    settings = docs[Path("queue-manifest.json")]
    done = docs[ARCHIVE_STAGE / "completed.json"]
    commits = docs[ARCHIVE_STAGE / "train/000001/commits.json"]
    pin = done["budget"]["checkpoint"]
    cp = _relocate_archive_path(pin["path"], base)
    q.require(commits["checkpoints"] == [pin] and pin["committed_decisions"] == TARGETS["replicate"],
              "Archive does not contain the capped endpoint")
    manifest, _ = e.pinned_json(cp / "manifest.json", root, pin["manifest_sha256"])
    state = cp / "state.npz"
    q.require(state == state.resolve() and state.is_file() and q.sha(state) == pin["state_sha256"],
              "Archive checkpoint state digest mismatch")
    train_run, _ = e.pinned_json(cp.parent / "run.json", root, commits["run_sha256"])
    environments = {"train": e.pinned_json(cp.parent / "environment.json", root, commits["environment_sha256"])[0]}
    for kind in ("feedback", "initial", "frozen"):
        recorded = done[kind]
        folder = _relocate_archive_path(recorded["run"], base)
        for name in ("run", "environment", "result", "evaluation"):
            artifact, _ = e.pinned_json(folder / f"{name}.json", root, recorded[f"{name}_sha256"])
            if kind == "feedback" and name == "environment":
                environments["development"] = artifact
    native, warp = [e.pinned_json(_relocate_archive_path(p["path"], base), base, p["sha256"])[0]
                    for p in settings["release_evidence"]]
    credibility = q.Queue.validate_release_evidence(native, warp)
    return dict(seed=settings["seed"], train_config=train_run["config"], learner_config=manifest["config"],
                 environments=environments, credibility=credibility,
                 implementation={p: train_run["source"]["sha256"][p] for p in RELEASE_FILES},
                 runtime=e.runtime_identity(train_run["python"], train_run["dependencies"].items()),
                 pins={str(root / p): h for p, h in ARCHIVE_DIGESTS.items()})


def normalized_contract(contracts):
    return dict(contracts, unified_worker={k: v for k, v in contracts["unified_worker"].items()
                                           if k not in ("seed", "nworld", "rollout_horizon")})


def isolated_cli(argv, attempt, run_root, lock_fd, stopping):
    cache = q.REPO / "outputs/c-connected-verification"
    q.require(cache.resolve() == cache, "Compiler cache must remain in this worktree")
    # NVRTC rejects lengthy temporary paths before any simulation runs.
    scratch_parent = Path(os.environ.get("BOULDER_SCRATCH_DIR", "/tmp")).resolve()
    q.require(scratch_parent.is_dir() and len(str(scratch_parent)) <= 48,
              f"Scratch directory missing or path too long for NVRTC: {scratch_parent}")
    with TemporaryDirectory(prefix="c-", dir=scratch_parent) as scratch:
        env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(q.REPO / "src"), str(q.REPO))),
                   PYTHONDONTWRITEBYTECODE="1", CUDA_CACHE_PATH=scratch, XDG_CACHE_HOME=scratch,
                   TMPDIR=scratch, BOULDER_LOCAL_CACHE_ROOT=str(cache))
        return q.run_cli(argv, attempt, run_root, lock_fd, stopping, env=env)


class ConnectedQueue(q.Queue):
    def __init__(self, args, fd, stopping, *, execute=isolated_cli):
        e.check_route(args.route)
        args.release = args.route == "replicate"
        args.worlds, args.horizon, args.dev_worlds = WORLDS, HORIZON, DEV_WORLDS
        args.sample_seeds, args.checkpoint_every = list(SAMPLE_SEEDS), CHECKPOINT_EVERY
        args.families = [RELEASE_FAMILY]
        super().__init__(args, fd, stopping, execute)
        self.route, self.target = args.route, TARGETS[args.route]
        self.archive = None
        self.training_admitted = False
        if self.release:
            archive_override = getattr(args, "archive_dir", None) or os.environ.get("BOULDER_C_RELEASE_ARCHIVE")
            self.archive = release_archive(Path(archive_override)) if archive_override is not None else release_archive()
            q.require(args.seed != self.archive["seed"], "Replication seed must differ from the archived seed")
            release_code = {p: q.sha(q.REPO / p) for p in RELEASE_FILES}
            q.require(release_code == self.archive["implementation"], "Archived release plant or controller code changed")
            self.family_name, self.task = RELEASE_FAMILY, "release"
            self.settings["archive"] = self.archive["pins"]
            self.settings["protocol"] = "historical_release_whole_pipeline_replication_not_ppo_attribution"
        else:
            path = args.readiness_dir / RECEIPTS[self.route]
            receipt, checksum = e.pinned_json(path, args.readiness_dir)
            q.require(type(receipt.get("schema")) is int and receipt["schema"] == 2,
                      "Corrected schema-2 readiness required; legacy evidence is historical only")
        implementation, runtime = e.project_sources(q.REPO), e.runtime_versions()
        if self.archive:
            q.require(runtime == self.archive["runtime"], "Runtime versions differ from the historical release protocol")
        else:
            self.receipt = sealer.validate_receipt(receipt, args.readiness_dir, self.route,
                                                  implementation=implementation, runtime=runtime)
            carrier = self.receipt["carrier"]
            self.preset, self.layout, self.distribution = carrier["preset"], carrier["layout"], carrier["distribution"]
            self.family_name, self.task = carrier["family"], carrier["task"]
            self.settings["physical_readiness"] = dict(path=str(path), sha256=checksum, evidence=self.receipt["evidence"],
                                                       handoff=self.receipt["handoff"])
        self.settings.update(schema="c-connected-queue-v2", route=self.route, target=self.target,
                             implementation=implementation, runtime=runtime, preset=self.preset, layout=self.layout,
                             distribution=self.distribution, families=[self.family_name], task=self.task)

    def revalidate(self):
        e.check_route(self.route)
        q.require(self.target == TARGETS[self.route] and self.target % self.batch == 0,
                  "Route requires the exact decision cap in full batches")
        implementation, runtime = e.project_sources(q.REPO), e.runtime_versions()
        q.require(implementation == self.settings["implementation"] and runtime == self.settings["runtime"],
                  "Queue project sources or runtime changed")
        if not self.release:
            pin = self.settings["physical_readiness"]
            receipt, _ = e.pinned_json(Path(pin["path"]), self.args.readiness_dir, pin["sha256"])
            sealer.validate_receipt(receipt, self.args.readiness_dir, self.route,
                                    implementation=implementation, runtime=runtime)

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
                q.require(cfg["operation"] == "train" and q.integer(cfg["max_transitions"], "max_transitions") == self.target
                          and cfg["unified_layout"] == self.layout and cfg["seed"] == self.args.seed
                          and cfg["nworld"] == WORLDS and cfg["rollout_horizon"] == HORIZON
                           and cfg["checkpoint_every"] == CHECKPOINT_EVERY
                           and not cfg.get("checkpoint") and not cfg.get("checkpoint_state_sha256")
                           and not cfg.get("checkpoint_manifest_sha256")
                          and not any(k.startswith("stance_bc_") for k in cfg) and "updates" not in cfg,
                          "Carrier preset is not a bounded scratch initializer")
                self.scratch_config = cfg
                self.settings["scratch_config"] = cfg
                if self.archive:
                    expected = dict(self.archive["train_config"], seed=self.args.seed)
                    q.require(e.same_json(cfg, expected), "Scratch configuration differs from the archived protocol")
            else:
                cfg = track._unified_task_config(parsed, track.PRESETS[self.preset].worker)
            self.condition(cfg["whole_body"], spec, kind == "train")
            q.require(cfg["unified_variant"] == "directional-v1", "Carrier is not variant C")
            q.require(track.case_policy_task(cfg["whole_body"]) == self.task,
                      "Track A does not register the carrier as case-tracked")
            if not self.release:
                q.require(cfg.get("task") == self.task, "Track A does not select the core worker task")

    def command(self, spec, cli_root, runtime):
        argv = super().command(spec, cli_root, runtime)
        pin = spec["source"]
        if not self.release and pin is not None:
            argv += ["--checkpoint-manifest-sha256", pin["manifest_sha256"],
                     "--checkpoint-state-sha256", pin["state_sha256"]]
        return argv

    @staticmethod
    def bank(spec, train):
        return spec.get("bank", q.Queue.bank(spec, train))

    def condition(self, stance, spec, train):
        super().condition(stance, spec, train)
        q.require(stance.get("task") == self.task, "Worker task differs from pinned carrier")

    def case_condition(self, case, spec, bank):
        return (case["family"] == self.family_name and case["split"] == bank and case["layout"] == self.layout
                and case["admitted"] is True)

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
            environment = contracts["environment"]
            xml = run / "model.xml"
            q.require(contracts["unified_worker"]["model_sha256"] == carrier["model_sha256"]
                      and xml == xml.resolve() and xml.is_file() and q.sha(xml) == carrier["model_sha256"]
                      and all(e.same_json({k: contracts[abi][k] for k in carrier[abi]}, carrier[abi])
                               for abi in ("action", "observation")), "Live carrier model or ABI differs from readiness")
            q.require(environment.get("physical_acceptance") == carrier["physical_acceptance"]
                      and e.same_json(contracts.get("normalization"), carrier["normalization"]),
                      "Live core acceptance or frozen identity normalization differs from readiness")
            q.require(environment.get("measurement_schema") == e.MEASUREMENT_SCHEMA
                      and environment.get("backend") == "mjx-warp"
                      and environment.get("connected") is (self.route == "connected-pilot")
                      and environment.get("clearance_control") is True,
                      "Live worker lacks the corrected Warp physical handoff for this route")
            if spec["kind"] == "feedback":
                preparation = q.read(run / "environment.json")["preparation"]
                action = preparation.get("positive_action")
                q.require(isinstance(action, list) and [e.number(x) for x in action] == [0.] * carrier["action"]["size"],
                          "Live feedback must use the all-zero action")
            archived = self.receipt["banks"][bank]["cases"]
        q.require(q.same_cases(report["cases"], archived) and set(report["initial_lane_cases"]) == set(ids),
                  f"Live {bank} cohort differs from pinned evidence")
        return contracts, report, ids

    def worker_run(self, attempt, spec):
        recorded = e.pinned_json(attempt / "attempt.json", self.root)[0]["argv"]
        expected = self.command(spec, attempt / "cli", self.args.runtime_s)
        at = expected.index("--runtime-s") + 1
        q.require(recorded[:at] == expected[:at] and recorded[at + 1:] == expected[at + 1:]
                  and len(recorded) == len(expected) and math.isfinite(float(recorded[at])) and float(recorded[at]) > 0,
                  f"Attempt command changed: {attempt}")
        run = super().worker_run(attempt, spec)
        if run:
            recorded = e.pinned_json(run / "run.json", self.root)[0]
            # Runner records a subset of the conservative queue source inventory.
            q.require(e.runtime_identity(recorded["python"], recorded["dependencies"].items()) == self.settings["runtime"],
                      "Live Runner runtime differs from the pinned protocol")
            sources = recorded["source"]["sha256"]
            q.require(all(sources.get(p) == h for p, h in self.settings["implementation"].items()
                          if Path(p).suffix in (".py", ".json", ".toml", ".yaml", ".yml")
                           or p.startswith("requirements")), "Live Runner project sources differ from the pinned protocol")
            config = recorded["config"]
            if not self.release:
                pin = spec["source"]
                q.require(config.get("task") == self.task and config.get("unified_variant") == "directional-v1",
                          "Runner does not select the pinned core worker task")
                q.require(config.get("checkpoint_manifest_sha256") == (pin["manifest_sha256"] if pin else None),
                          "Runner checkpoint manifest pin mismatch")
            if spec["kind"] == "train":
                q.require(q.integer(config["max_transitions"], "worker max_transitions") == spec["remaining_decisions"]
                          and not any(k.startswith("stance_bc_") for k in config) and "updates" not in config,
                          "Worker training config does not enforce the exact remaining cap")
                if spec["source"] is None:
                    q.require(e.same_json(config, self.scratch_config),
                              "Recorded scratch configuration differs from the pinned protocol")
        return run

    def evaluation(self, run, spec, cohort):
        """Check corrected feedback rows before eval_stage seals the completed stage.

        The corrected worker advertises measurement_schema and backend in its
        environment contract and emits named episode_metrics, simulated_seconds
        and operational_abort per lane. Legacy result rows are not upgraded here.
        """
        checked = super().evaluation(run, spec, cohort)
        if checked is None or self.release or spec["kind"] != "feedback":
            return checked
        summary, cohort = checked
        bank = self.bank(spec, False)
        result, _ = e.pinned_json(run / "result.json", self.root, summary["result_sha256"])
        profiles, _ = e.pinned_json(run / "evaluation.json", self.root, summary["evaluation_sha256"])
        q.require(e.same_json(result["evaluations"], profiles), "Live evaluation files disagree")
        expected = {row["case_id"]: row for row in self.receipt["banks"][bank]["positive"]}
        rows = profiles[0]["rows"]
        failures = []
        for row in rows:
            case = row["reset_case"]
            try:
                q.require(row["done"] is True and row["success"] is True and row["terminated"] is True
                          and row.get("operational_abort") is False and row["failure"] == 0,
                          "Feedback lane did not complete a guard-clean transfer or release")
                metrics = e.check_physical(row["episode_metrics"], self.route, positive=True,
                                           elapsed=row["simulated_seconds"])
                e.comparable_start(expected[case], metrics)
            except (q.QueueError, KeyError, TypeError, OverflowError) as exc:
                failures.append(dict(world=row["world"], case_id=case, reason=str(exc)))
        physical = dict(bank=bank, measurement_schema=e.MEASUREMENT_SCHEMA, lanes=len(rows),
                        passed=len(rows) - len(failures), failures=failures)
        if failures:
            self.event("feedback_physical_gate_failed", **physical)
            raise q.QueueError(f"Live {bank} physical feedback failed: {failures[0]['reason']}")
        return dict(summary, physical_feedback=physical), cohort

    def checkpoints(self, run, spec):
        pins, best = super().checkpoints(run, spec)
        for pin in pins:
            manifest, _ = e.pinned_json(Path(pin["path"]) / "manifest.json", self.root, pin["manifest_sha256"])
            if self.archive:
                q.require(manifest["config"] == self.archive["learner_config"],
                           "Learner settings differ from the archived protocol")
            else:
                source = spec["source"]
                q.require(manifest["config"].get("normalization") == e.NORMALIZATION["id"],
                          "Core checkpoint does not use frozen identity normalization")
                q.require(manifest["curriculum"]["initialization"].get("manifest_sha256")
                          == (source["manifest_sha256"] if source else None),
                          "Core checkpoint source manifest pin mismatch")
        return pins, best

    def launch(self, stage, spec):
        self.revalidate()
        q.require(spec["family"] == self.family_name, "Launch family differs from pinned route")
        pin = spec["source"]
        if spec["kind"] == "train":
            committed = q.integer(pin["committed_decisions"], "source decisions", 1) if pin else 0
            remaining = q.integer(spec["remaining_decisions"], "remaining decisions", 1)
            q.require(not self.args.readiness_only and committed + remaining == self.target
                      and committed % self.batch == remaining % self.batch == 0,
                      "Launch must enforce the exact remaining route budget")
            q.require(self.training_admitted, "Training requires verified feedback and baseline from this queue")
        if pin:
            path = Path(pin["path"])
            q.require(path.is_relative_to(self.root) and path == path.resolve()
                      and q.sha(path / "state.npz") == pin["state_sha256"]
                      and q.sha(path / "manifest.json") == pin["manifest_sha256"], "Launch checkpoint pin changed")
        super().launch(stage, spec)
        self.revalidate()

    def check_manifest(self):
        path = self.root / "queue-manifest.json"
        if path.exists():
            recorded, _ = e.pinned_json(path, self.root)
            q.require(e.same_json(recorded, self.settings),
                      "Pinned record changed; historical queue roots cannot be upgraded in place")

    def run(self):
        self.revalidate()
        self.check_manifest()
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
            if self.release:
                # Historical comparison uses the original at-least-one-case gate.
                rows = feedback[bank]["scores"]["positive"]["by_case"].values()
                q.require(any(row["success"] > 0 for row in rows), f"{bank} feedback did not meet the historical gate")
        initial, _ = self.eval_stage(self.root / "initial", self.spec(family, "initial"), cohort)
        if initial is None or self.stopping():
            return 130
        if self.args.readiness_only:
            self.event("readiness_complete", route=self.route, seed=self.args.seed, feedback=feedback, initial=initial)
            return 0
        self.revalidate()
        plan = dict(target_decisions=self.target, source=None, seed=self.args.seed, route=self.route)
        q.seal(self.root / "plan.json", plan)
        self.training_admitted = True
        try:
            pin = self.train_stage(self.root / "train", family, None, self.target, launch=True)
        finally:
            self.training_admitted = False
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
               frozen=frozen, development_comparison=comparison,
               protocol=self.settings.get("protocol", e.MEASUREMENT_SCHEMA),
               scope="descriptive_development_not_qualification"))
        self.event("completed", **budget, development_comparison=comparison)
        return 130 if self.stopping() else 0


def protect_root(root, readiness, archive=None):
    archive_base = (ARCHIVE if archive is None else Path(archive)).resolve()
    for protected in (archive_base, readiness.resolve()):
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
    parser.add_argument("--archive-dir", type=Path, default=None,
                        help="Optional relocated c-release archive root for --route replicate")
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
        e.check_route(args.route)
        q.require(args.queue_root == args.queue_root.resolve(), "Queue path contains a symlink")
        protect_root(args.queue_root, args.readiness_dir,
                     archive=args.archive_dir or os.environ.get("BOULDER_C_RELEASE_ARCHIVE"))
        queue = ConnectedQueue(args, None, stopping)
        queue.check_cli()
        queue.check_manifest()
        if not (args.run or args.readiness_only):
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
