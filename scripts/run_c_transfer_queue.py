#!/usr/bin/env python3
"""Run the bounded C transfer or opt-in release queue via the foreground Track A CLI."""

import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import sys
import tempfile
import time


REPO = Path(__file__).resolve().parents[1]
PRESET = "unified_c_transfer_v1"
BUDGETS = {"100k": 100_000, "500k": 500_000, "1M": 1_000_000, "5M": 5_000_000}
LAYOUT = "asymmetric_high_step"
RELEASE_PRESET = "unified_c_release_v1"
RELEASE_LAYOUT = "c_release_high_step"
RELEASE_FAMILY = "release_ready"
TIERS = tuple(BUDGETS)


class QueueError(RuntimeError):
    pass


def require(ok, message):
    if not ok:
        raise QueueError(message)


def integer(value, label, minimum=0):
    require(type(value) is int and value >= minimum, f"Invalid {label}: {value!r}")
    return value


def read(path):
    return json.loads(path.read_text())


def fsync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temp, path)
            fsync_dir(path.parent)
        finally:
            temp.unlink(missing_ok=True)


def seal(path, value):
    if path.exists():
        require(read(path) == value, f"Pinned record changed: {path}")
    else:
        publish(path, value)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def mkdir(path):
    if not path.exists():
        path.mkdir()
        fsync_dir(path.parent)


@contextmanager
def lock(path):
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        opened, named = os.fstat(fd), path.lstat()
        require(stat.S_ISREG(opened.st_mode) and opened.st_uid == os.getuid() and opened.st_nlink == 1
                and (opened.st_dev, opened.st_ino) == (named.st_dev, named.st_ino), f"Invalid lock: {path}")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise QueueError(f"Queue or previous worker is still active ({path})") from exc
        yield fd  # Close, do not unlock: the foreground child may still hold this open description.
    finally:
        os.close(fd)


def same_cases(left, right):
    """Exact case recipe with bounded tolerances for measured Warp telemetry."""
    if len(left) != len(right):
        return False
    for a, b in zip(left, right, strict=True):
        pa, pb = (dict(x) for x in (a, b))
        la, lb = (p.pop("measured_start_load_n", None) for p in (pa, pb))
        ga, gb = (p.pop("actual_gap_m", None) for p in (pa, pb))
        if pa != pb or (ga is None) != (gb is None):
            return False
        if ga is not None and not (math.isfinite(ga) and math.isfinite(gb) and abs(ga-gb) <= .000005):
            return False
        if (la is None) != (lb is None) or (la is not None and not
                (math.isfinite(la) and math.isfinite(lb) and abs(la-lb) <= .05)):
            return False
    return True


def request_worker_stop(run_root):
    """Signal only the worker for this unique attempt, after its handler is installed."""
    for entry in Path("/proc").iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            fd = os.pidfd_open(int(entry.name))
        except OSError:
            continue
        try:
            args = (entry / "cmdline").read_bytes().split(b"\0")
            if b"scripts.local_gpu_worker" not in args or b"--output" not in args:
                continue
            output = Path(os.fsdecode(args[args.index(b"--output") + 1]))
            if output.parent == run_root and (output / "progress.json").is_file():
                signal.pidfd_send_signal(fd, signal.SIGUSR1)
                return True
        except (OSError, IndexError):
            continue
        finally:
            os.close(fd)
    return False


def run_cli(argv, attempt, run_root, lock_fd, stopping, *, env=None):
    with (attempt / "cli.stdout.log").open("xb") as out, (attempt / "cli.stderr.log").open("xb") as err:
        proc = subprocess.Popen(argv, cwd=REPO, env=env, stdout=out, stderr=err, start_new_session=True,
                                pass_fds=(lock_fd,))
        sent = False
        while proc.poll() is None:
            if not sent and stopping():
                sent = request_worker_stop(run_root)
            time.sleep(.25)
        for stream in (out, err):
            os.fsync(stream.fileno())
        return proc.returncode


def sync_run(run, attempt):
    # Worker JSON/checkpoint files are fsynced before rename; persist their directory entries too.
    for directory in (run, *run.parents):
        fsync_dir(directory)
        if directory == attempt:
            break


def pin_source(pin):
    return dict(path=pin["path"], state_sha256=pin["state_sha256"]) if pin else dict(path=None, state_sha256=None)


def source_matches(identity, pin):
    return all(key in identity and identity[key] == value for key, value in pin_source(pin).items())


class Queue:
    def __init__(self, args, lock_fd, stopping, execute=run_cli):
        self.args, self.root, self.lock_fd = args, args.queue_root, lock_fd
        self.stopping, self.execute = stopping, execute
        self.batch = args.worlds * args.horizon
        self.release = args.release
        self.distribution = "fixed"
        self.preset, self.layout = (RELEASE_PRESET, RELEASE_LAYOUT) if self.release else (PRESET, LAYOUT)
        self.settings = dict(schema=1, preset=self.preset, layout=self.layout, families=args.families,
                             seed=args.seed, sample_seeds=args.sample_seeds, worlds=args.worlds,
                             horizon=args.horizon, dev_worlds=args.dev_worlds,
                             checkpoint_every=args.checkpoint_every)
        self.evidence = getattr(args, "release_evidence", None)
        if self.evidence:
            native, warp = (read(path) for path in self.evidence)
            self.credibility = self.validate_release_evidence(native, warp)
            self.settings["release_evidence"] = [{"path": str(path), "sha256": sha(path)} for path in self.evidence]

    @staticmethod
    def validate_release_evidence(native, warp):
        eq = native["equilibrium"]["loaded_without_3"]
        residual = eq["free_root_residual"]
        report, rows = warp["admission"], warp["episodes"]
        ids = {r["case_id"] for r in report["cases"] if r["admitted"] is True}
        require(eq["status"] == "feasible" and len(residual) == 6 and all(abs(x) <= 1e-6 for x in residual)
                and len(eq["torque_targets_Nm"]) == 27 and native["departure_observed"] is True,
                "Missing conservative equilibrium and Native departure evidence")
        require(warp["connected"] is False and warp["optimizer_updates"] == 0 and len(rows) == 2
                and report["bank"] == "train" and report["family"] == "release_loaded"
                and report["layout"] == RELEASE_LAYOUT and report["model_sha256"] == native["model_sha256"]
                and ids == {r["case"] for r in rows}, "Wrong Warp loaded-source evidence cohort")
        for row in rows:
            p = row["metrics"]
            require(p["initial_source_n"] >= .8*p["full_reference_n"] > 0.
                    and 0. <= p["minimum_clean_source_n"] < .5*p["initial_source_n"]
                    and p["reward_unload"] > .15, "Insufficient measured loaded-source progress")
        return {"model_sha256": native["model_sha256"], "case_ids": sorted(ids),
                "kind": "static_equilibrium_and_observed_partial_progress_not_controller_qualification"}

    def event(self, event, **data):
        row = dict(event=event, utc=time.time(), **data)
        with (self.root / "queue.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        fsync_dir(self.root)
        print(json.dumps(row), flush=True)

    def profiles(self, kind):
        if kind == "feedback":
            return [dict(label="positive", mode="positive")]
        return [dict(label="mean", mode="mean"), *[
            dict(label=f"{mode}-{seed}", mode=mode, seed=seed)
            for mode in ("gaussian", "random") for seed in self.args.sample_seeds]]

    def spec(self, family, kind, pin=None, remaining=None):
        return dict(family=family, kind=kind, source=pin, remaining_decisions=remaining)

    @staticmethod
    def bank(spec, train):
        return "train" if train else "development"

    def command(self, spec, cli_root, runtime):
        a = self.args
        kind, pin = spec["kind"], spec["source"]
        train = kind == "train"
        argv = [sys.executable, "-B", str(REPO / "scripts/train_track_a.py"), "start" if train else "eval",
                "--run-root", str(cli_root), "--stance-goal-family", spec["family"], "--unified-layout", self.layout,
                 "--stance-distribution", self.distribution, "--stance-eval-bank", self.bank(spec, train),
                "--worlds", str(a.worlds if train else a.dev_worlds), "--runtime-s", str(runtime)]
        if train or pin is None:
            argv += ["--preset", self.preset, "--seed", str(a.seed)]
        if train:
            argv += ["--horizon", str(a.horizon), "--transitions", str(spec["remaining_decisions"]),
                     "--checkpoint-every", str(a.checkpoint_every)]
            return argv + (["--resume", pin["path"]] if pin else [])
        argv += ["--checkpoint", pin["path"]] if pin else ["--initial-policy"]
        if kind == "feedback":
            return argv + ["--mode", "positive"]
        return argv + ["--mode", "gaussian", "--seeds", *map(str, a.sample_seeds), *[
            flag for seed in a.sample_seeds for flag in ("--random-seed", str(seed))]]

    def launch(self, stage, spec):
        if self.stopping():
            return
        # A numbered attempt becomes visible only after its intent is durable.
        temp = Path(tempfile.mkdtemp(prefix=".pending-", dir=stage))
        attempt = stage / f"{len(self.attempts(stage)) + 1:06d}"
        cli_root = attempt / "cli"
        argv = self.command(spec, cli_root, self.args.runtime_s)
        publish(temp / "attempt.json", dict(spec=spec, argv=argv))
        temp.rename(attempt)
        fsync_dir(stage)
        self.event("launch", attempt=str(attempt), **spec)
        if not self.stopping():
            code = self.execute(argv, attempt, self.runner_root(attempt, spec), self.lock_fd, self.stopping)
            publish(attempt / "exit.json", dict(returncode=code))
            self.event("cli_exit", attempt=str(attempt), returncode=code)

    @staticmethod
    def attempts(stage):
        attempts = sorted(p for p in stage.iterdir() if re.fullmatch(r"[0-9]{6}", p.name))
        require([p.name for p in attempts] == [f"{i:06d}" for i in range(1, len(attempts) + 1)],
                f"Missing attempt under {stage}")
        return attempts

    @staticmethod
    def runner_root(attempt, spec):
        root = attempt / "cli"
        return root if spec["kind"] == "train" else root / "evals"

    def worker_run(self, attempt, spec):
        require(read(attempt / "attempt.json")["spec"] == spec, f"Attempt lineage mismatch: {attempt}")
        root = self.runner_root(attempt, spec)
        if not root.exists():
            return None
        # The launcher inherits the queue lock; an orphan worker also holds Runner's own lock.
        with lock(root / ".account.lock"):
            dirs = [p for p in root.iterdir() if p.is_dir() and (p / "run.json").is_file()]
            require(len(dirs) <= 1, f"Ambiguous runner outputs under {root}")
            if not dirs:
                return None
            run = dirs[0]
            cfg = read(run / "run.json")["config"]
            train = spec["kind"] == "train"
            self.condition(cfg.get("whole_body", {}), spec, train)
            require(cfg.get("operation") == ("train" if train else "evaluate")
                    and cfg.get("unified_layout") == self.layout
                    and cfg.get("seed") == self.args.seed
                    and cfg.get("nworld") == (self.args.worlds if train else self.args.dev_worlds),
                    f"Runner configuration mismatch: {run}")
            pin = spec["source"]
            require(cfg.get("checkpoint") == (pin["path"] if pin else None)
                    and cfg.get("checkpoint_state_sha256") == (pin["state_sha256"] if pin else None),
                    f"Runner checkpoint pin mismatch: {run}")
            if train:
                require(cfg.get("rollout_horizon") == self.args.horizon
                        and cfg.get("max_transitions") == spec["remaining_decisions"]
                        and cfg.get("checkpoint_every") == self.args.checkpoint_every
                        and cfg.get("checkpoint_mode", "resume") == "resume"
                        and not cfg.get("stance_bc_steps") and "updates" not in cfg,
                        f"Runner training budget mismatch: {run}")
            else:
                require(cfg.get("initial_policy", False) is (pin is None)
                        and cfg.get("profiles") == [p for p in self.profiles(spec["kind"]) if p["mode"] != "mean"],
                        f"Runner evaluation profile mismatch: {run}")
            return run

    def condition(self, stance, spec, train):
        require(stance.get("goal_family") == spec["family"] and stance.get("distribution") == self.distribution
                and (not self.release or stance.get("task") == "release")
                and stance.get("eval_bank") == self.bank(spec, train),
                f"Worker stance condition mismatch for {spec['family']}")

    def case_condition(self, case, spec, bank):
        return (case["family"] == spec["family"] and case["split"] == bank
                and (not self.release or case.get("layout") == self.layout))

    def worker_contract(self, contracts, spec, train):
        worker = contracts["unified_worker"]
        self.condition(worker["whole_body"], spec, train)
        require(worker.get("layout") == self.layout and worker.get("seed") == self.args.seed
                and worker.get("nworld") == (self.args.worlds if train else self.args.dev_worlds)
                and (not train or worker.get("rollout_horizon") == self.args.horizon),
                "Worker contract has a different layout, reset seed or batch")
        if self.release:
            action = contracts.get("action", {})
            require(action.get("size") == action.get("active") == 31 and bool(action.get("id")),
                    "Worker does not have a 31-action release contract")

    def reset_cohort(self, run, spec, train):
        environment = read(run / "environment.json")
        contracts, preparation = environment["contracts"], environment["preparation"]
        self.worker_contract(contracts, spec, train)
        require(preparation["initial_state_admitted"] is True, "Worker did not admit the initial state")
        if self.release and spec["kind"] == "feedback":
            require(preparation.get("positive_action") == [0.] * 31, "Release feedback must use the all-zero action")
        report = preparation["curriculum_report"]
        cases, lanes = report["cases"], report["initial_lane_cases"]
        case_ids = [integer(c["case_id"], "reset case ID") for c in cases]
        bank = self.bank(spec, train)
        require(report["bank"] == bank and report["layout"] == self.layout
                and len(set(case_ids)) == len(case_ids) and bool(case_ids)
                and all(self.case_condition(c, spec, bank) for c in cases)
                and len(lanes) == (self.args.worlds if train else self.args.dev_worlds)
                and all(type(c) is int for c in lanes) and set(lanes) <= set(case_ids)
                and (train or set(lanes) == set(case_ids)), f"Wrong {bank} reset cases or incomplete case coverage")
        return contracts, report, case_ids

    def checkpoints(self, run, spec):
        source = spec["source"]
        start = source["committed_decisions"] if source else 0
        end = start + spec["remaining_decisions"]
        by_path = {}
        training_contract = None
        for cp in sorted(run.glob("checkpoint-*")):
            manifest_path = cp / "manifest.json"
            if not manifest_path.is_file():
                continue  # A half-written state is not a commit.
            match = re.fullmatch(r"checkpoint-([0-9]{10})", cp.name)
            require(match and cp == cp.resolve() and not manifest_path.is_symlink()
                    and not (cp / "state.npz").is_symlink(), f"Invalid checkpoint path: {cp}")
            manifest = read(manifest_path)
            decisions = int(match[1]) * self.batch
            state_sha = sha(cp / "state.npz")
            require(manifest["schema"] == "boulder_gpu_learner_v1"
                    and manifest["state_sha256"] == state_sha and manifest["dynamics_state_saved"] is False
                    and manifest.get("resume_semantics") == "fresh_admitted_episode_resets_not_bit_exact_rollout"
                    and start <= decisions <= end, f"Invalid committed checkpoint: {cp}")
            if training_contract is None:
                training_contract, report, _ = self.reset_cohort(run, spec, True)
                if source:
                    source_run = Path(source["path"]).parent
                    saved_contract, saved_report, _ = self.reset_cohort(source_run, spec, True)
                    require(training_contract == saved_contract and same_cases(report["cases"], saved_report["cases"])
                            and report["initial_lane_cases"] == saved_report["initial_lane_cases"],
                            "Exact resume changed the admitted training reset cohort")
            require(manifest["contracts"] == training_contract, f"Checkpoint and admitted training condition disagree: {cp}")
            provenance = manifest["curriculum"]
            require(provenance["teacher_free"] is True and source_matches(provenance["initialization"], source),
                    f"Checkpoint source mismatch: {cp}")
            counts = manifest["external_cost_totals"]
            require(integer(counts["training_interactions"], "checkpoint interactions") >= decisions - start,
                    f"Checkpoint interaction count below committed decisions: {cp}")
            by_path[str(cp)] = dict(path=str(cp), state_sha256=state_sha, manifest_sha256=sha(manifest_path),
                                    committed_decisions=decisions)
        best = max(by_path.values(), key=lambda p: p["committed_decisions"], default=None)
        latest_path = run / "latest.json"
        if latest_path.exists():
            latest = read(latest_path)
            require(latest["checkpoint"] in by_path
                    and latest["state_sha256"] == by_path[latest["checkpoint"]]["state_sha256"],
                    f"latest.json points to an invalid or missing commit: {run}")
        result_path = run / "result.json"
        if result_path.exists():
            result = read(result_path)
            self.worker_contract(result["contracts"], spec, True)
            total = integer(result["cumulative_learner_counters"]["environment_transitions"], "learner decisions")
            delta = integer(result["fresh_learner_counter_deltas"]["environment_transitions"], "new learner decisions")
            require(total == (best["committed_decisions"] if best else start) and total == start + delta
                    and result["cumulative_learner_counters"]["rollouts"] == total // self.batch
                    and result["final_checkpoint"] == (best["path"] if best else None)
                    and source_matches(result["initial_checkpoint"], source), f"Worker commit accounting mismatch: {run}")
            require(result["complete"] is not True or total == end, f"Worker claimed completion below budget: {run}")
        return list(by_path.values()), best if best and best["committed_decisions"] > start else source

    def evaluation(self, run, spec, cohort):
        path = run / "result.json"
        if not path.exists():
            return None
        result = read(path)
        if result["complete"] is False and result["status"] == "interrupted":
            return None
        require(result["complete"] is True and result["status"] == "completed"
                and result["counts"]["training_interactions"] == result["counts"]["optimizer_attempts"] == 0
                and result["teacher_free"] is True and result["final_checkpoint"] is None,
                f"Result is not a completed frozen evaluation: {run}")
        self.worker_contract(result["contracts"], spec, False)
        pin = spec["source"]
        identity = result["initial_checkpoint"]
        require(source_matches(identity, pin) and (pin is not None or (
            identity.get("mode") == "seeded_initial_policy" and identity.get("seed") == self.args.seed)),
            "Evaluation policy source mismatch")
        contracts, report, case_ids = self.reset_cohort(run, spec, False)
        require(contracts == result["contracts"] and report == result["curriculum_report"],
                "Development admission and result disagree")
        cases, lanes = report["cases"], report["initial_lane_cases"]
        actual = dict(contracts=contracts, cases=cases, lanes=lanes)
        require(cohort is None or (actual["contracts"] == cohort["contracts"] and actual["lanes"] == cohort["lanes"]
                and same_cases(actual["cases"], cohort["cases"])),
                "Development cases, lane order, reset seed or contracts changed")
        profiles = result["evaluations"]
        require(profiles == read(run / "evaluation.json")
                and [r["profile"] for r in profiles] == self.profiles(spec["kind"]), "Wrong frozen profile set or seeds")
        scores, latent = {}, {}
        total_calls = 0
        for r in profiles:
            profile = r["profile"]
            require(r["complete"] is True and r["stats_adaptation"] is False and r["optimizer_updates"] == 0
                    and r["checkpoint"] == identity, "Incomplete or non-frozen evaluation profile")
            rows = r["rows"]
            require(len(rows) == len(lanes), "Missing evaluation lanes")
            successes = Counter()
            failures = Counter()
            for i, (row, case) in enumerate(zip(rows, lanes, strict=True)):
                failure = integer(row["failure"], "failure code")
                require(row["world"] == i and type(row["reset_case"]) is int and row["reset_case"] == case
                        and row["done"] is True and type(row["success"]) is bool
                        and (not row["success"] or (not failure and row["terminated"] is True)),
                        "Evaluation lane, reset case or outcome mismatch")
                total_calls += integer(row["decisions"], "evaluation lane decisions", 1)
                successes[case] += row["success"]
                failures[case] += bool(failure)
            n, s = len(lanes), sum(successes.values())
            require(all(r["summary"][k] == v for k, v in dict(episodes=n, completed=n, successes=s,
                        success_rate=s / n, failures=sum(failures.values())).items()), "Profile summary disagrees with lanes")
            require(set(r["reset_cases"]) == set(map(str, case_ids)), "Wrong per-case report inventory")
            for case, count in Counter(lanes).items():
                require(all(r["reset_cases"][str(case)][k] == v for k, v in dict(
                    lanes=count, completed=count, success=successes[case], guard_failures=failures[case]).items()),
                    "Per-case summary disagrees with lanes")
            label = profile["label"]
            scores[label] = dict(successes=s, episodes=n, by_case=dict(r["reset_cases"]))
            if "seed" in profile:
                std = r["latent_std"]
                require(bool(std) and all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in std),
                        "Invalid sampled profile scale")
                latent[label] = std
        require(total_calls == result["counts"]["evaluation_interactions"], "Evaluation decisions disagree with lanes")
        if latent:
            require(all(std == next(iter(latent.values())) for std in latent.values()),
                    "Gaussian and random controls do not use the same policy scale")
        return dict(run=str(run), run_sha256=sha(run / "run.json"), result_sha256=sha(path),
                    environment_sha256=sha(run / "environment.json"),
                    evaluation_sha256=sha(run / "evaluation.json"), scores=scores), actual

    def eval_stage(self, stage, spec, cohort=None, *, launch=True):
        mkdir(stage)

        def recover():
            success = None
            for attempt in self.attempts(stage):
                require(success is None, f"Attempt exists after completed evaluation: {stage}")
                run = self.worker_run(attempt, spec)
                if run:
                    success = self.evaluation(run, spec, cohort)
                    if success:
                        sync_run(run, attempt)
            marker = stage / "completed.json"
            if success:
                seal(marker, success[0])
            else:
                require(not marker.exists(), f"Completed evaluation artifacts are missing: {stage}")
            return success

        success = recover()
        if success is None and launch and not self.stopping():
            self.launch(stage, spec)
            success = recover()
        if success is None and not self.stopping():
            raise QueueError(f"No complete evaluation at {stage}; inspect logs before restarting")
        return success or (None, cohort)

    def train_stage(self, stage, family, source, target, *, launch):
        mkdir(stage)

        def recover():
            pin = source
            for attempt in self.attempts(stage):
                committed = pin["committed_decisions"] if pin else 0
                require(committed < target, f"Training attempt exists after target was committed: {stage}")
                spec = self.spec(family, "train", pin, target - committed)
                run = self.worker_run(attempt, spec)
                pinfile = attempt / "commits.json"
                if run:
                    pins, pin = self.checkpoints(run, spec)
                    sync_run(run, attempt)
                    seal(pinfile, dict(checkpoints=pins, run_sha256=sha(run / "run.json"),
                                       environment_sha256=sha(run / "environment.json") if pins else None))
                else:
                    require(not pinfile.exists(), f"Previously observed runner output is missing: {attempt}")
            return pin

        pin = recover()
        committed = pin["committed_decisions"] if pin else 0
        if committed < target and launch and not self.stopping():
            self.launch(stage, self.spec(family, "train", pin, target - committed))
            pin = recover()
        return pin

    def promotion(self, initial, frozen):
        scores = frozen["scores"]
        labels = [f"gaussian-{s}" for s in self.args.sample_seeds]
        mean = scores["mean"]["successes"]
        sampled = sum(scores[k]["successes"] for k in labels)
        initial_mean = initial["scores"]["mean"]["successes"]
        initial_sampled = sum(initial["scores"][k]["successes"] for k in labels)
        random = sum(scores[f"random-{s}"]["successes"] for s in self.args.sample_seeds)
        cases = scores["mean"]["by_case"]
        before = initial["scores"]["mean"]["by_case"]
        efficiency = self.ceiling_efficiency(before, cases)
        ceiling_pass = (mean == initial_mean == scores["mean"]["episodes"] and sampled >= max(initial_sampled, random)
                        and all(sum(scores[k]["by_case"][case]["success"] for k in labels) >=
                                sum(initial["scores"][k]["by_case"][case]["success"] for k in labels)
                                for case in cases) and efficiency)
        return dict(eligible=(mean > initial_mean and sampled > max(initial_sampled, random)) or ceiling_pass,
                    efficiency_at_ceiling=ceiling_pass,
                    mean=mean, initial_mean=initial_mean, gaussian=sampled, initial_gaussian=initial_sampled,
                    matched_random=random)

    @staticmethod
    def ceiling_efficiency(before, after):
        fields = ("absolute_work_j", "reward_time")
        ratios = []
        for case in before:
            a, b = (x[case].get("completed_episode_metrics", {}) for x in (before, after))
            row = []
            for name in fields:
                x, y = a.get(name), b.get(name)
                if x is None or y is None or not all(math.isfinite(v) for v in (x, y)) or x*y <= 0.:
                    return False
                row.append(y/x)
            ratios.append(row)
        # All deterministic lanes succeeded. Require a material improvement on
        # every case without trading it for greater work or a longer dwell/run.
        return bool(ratios) and any(all(row[k] <= .95 and row[1-k] <= 1.01 for row in ratios) for k in (0, 1))

    def family(self, family):
        base = self.root / family
        mkdir(base)
        launch = self.args.budget == TIERS[0]
        feedback, cohort = self.eval_stage(base / "feedback", self.spec(family, "feedback"), launch=launch)
        if feedback is None:
            return False
        feedback_pass = all(row["success"] > 0 for row in feedback["scores"]["positive"]["by_case"].values())
        if family == "release_loaded" and self.evidence:
            require(cohort["contracts"]["unified_worker"]["model_sha256"] == self.credibility["model_sha256"],
                    "Loaded pilot model differs from its physical evidence")
            self.event("credible_pilot_admission", family=family, feedback_pass=feedback_pass, **self.credibility)
        else:
            require(feedback_pass, f"{family}: feedback did not pass every development case; training blocked")
        initial, _ = self.eval_stage(base / "initial", self.spec(family, "initial"), cohort, launch=launch)
        if initial is None:
            return False
        if getattr(self.args, "readiness_only", False):
            self.event("readiness_complete", family=family, feedback=feedback["scores"], initial=initial["scores"])
            return True
        pin = None
        for tier in TIERS[:TIERS.index(self.args.budget) + 1]:
            current = tier == self.args.budget
            stage = base / tier
            require(current or (stage / "completed.json").is_file(), f"{family}: finish {tier} before promoting")
            mkdir(stage)
            requested = 32768 if family == "release_loaded" and self.evidence else BUDGETS[tier]
            target = requested // self.batch * self.batch
            start = pin["committed_decisions"] if pin else 0
            plan = dict(requested_decisions=requested, rounded_target_decisions=target, start_decisions=start,
                        rounding_loss=requested - target, source=pin)
            seal(stage / "plan.json", plan)
            pin = self.train_stage(stage / "train", family, pin, target, launch=current)
            committed = pin["committed_decisions"] if pin else 0
            complete = committed == target
            if not complete:
                require(not (stage / "completed.json").exists(), f"Completed training commits are missing: {stage}")
            budget = dict(plan, committed_decisions=committed, remaining_decisions=target - committed,
                          budget_status=("complete_rounded_budget" if complete else
                                         "partial_budget_resume_needed" if committed > start else "no_new_commit"),
                          checkpoint=pin)
            publish(stage / "budget.json", budget)
            if not complete:
                self.event("budget_incomplete", family=family, tier=tier, **budget)
                return False  # Never treat a shorter checkpoint as the scheduled frozen endpoint.
            frozen, _ = self.eval_stage(stage / "frozen-dev", self.spec(family, "frozen", pin), cohort, launch=current)
            if frozen is None:
                return False
            gate = self.promotion(initial, frozen)
            seal(stage / "completed.json", dict(budget=budget, feedback=feedback, initial=initial,
                                                frozen=frozen, promotion=gate))
            if current:
                self.event("completed", family=family, tier=tier, **budget, promotion=gate)
            else:
                require(gate["eligible"], f"{family}: {tier} did not pass the matched development promotion gate")
        return True

    def run(self):
        if self.release:
            require(self.args.budget == TIERS[0] and (self.args.families == [RELEASE_FAMILY]
                    or (self.evidence and self.args.families == ["release_loaded"])),
                    "Release queue only allows configured bounded release pilots")
        seal(self.root / "queue-manifest.json", self.settings)
        for family in self.args.families:
            if self.stopping() or not self.family(family):
                if self.stopping():
                    self.event("stopped", family=family)
                    return 130
                return 1
        if self.stopping():
            self.event("stopped")
            return 130
        return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue-root", required=True, type=lambda p: Path(p).resolve())
    parser.add_argument("--budget", choices=TIERS, default="100k", help="Cumulative target; larger tiers require prior results")
    parser.add_argument("--release", action="store_true", help="Use a separate root for the release_ready pilot (100k only)")
    parser.add_argument("--release-evidence", nargs=2, type=lambda p: Path(p).resolve(), metavar=("NATIVE", "WARP"),
                        help="Opt in to a separate capped 32768-decision loaded release pilot with pinned evidence")
    parser.add_argument("--include-land-approach", action="store_true", help="Opt in to a separate feedback-gated landing pilot")
    parser.add_argument("--readiness-only", action="store_true", help="Run only feedback and seeded development baselines; never train")
    parser.add_argument("--seed", type=int, default=42, help="Training, initial-policy and matched reset seed")
    parser.add_argument("--sample-seeds", type=int, nargs="+", default=[3101, 3102, 3103])
    parser.add_argument("--worlds", type=int, default=256)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--dev-worlds", type=int, default=24)
    parser.add_argument("--checkpoint-every", type=int, default=5)
    parser.add_argument("--runtime-s", type=float, default=1800, help="Per-job Track A runner wall limit")
    a = parser.parse_args(argv)
    if a.readiness_only and a.budget != TIERS[0]:
        parser.error("--readiness-only does not select a training tier")
    if a.release and (a.budget != TIERS[0] or a.include_land_approach):
        parser.error("--release allows only the 100k tier and cannot be combined with --include-land-approach")
    if a.release_evidence and (not a.release or a.worlds*a.horizon > 32768):
        parser.error("--release-evidence requires --release and a batch no larger than the loaded pilot")
    a.families = (["release_loaded" if a.release_evidence else RELEASE_FAMILY] if a.release else
                  ["land_near"] + (["land_approach"] if a.include_land_approach else []))
    if not (1 <= a.worlds <= 4096 and 1 <= a.dev_worlds <= 4096 and a.horizon > 0
            and 0 < a.worlds * a.horizon <= BUDGETS["100k"] and a.checkpoint_every > 0
            and math.isfinite(a.runtime_s) and a.runtime_s > 0
            and len(set(a.sample_seeds)) == len(a.sample_seeds)
            and all(0 <= s < 2**32 for s in [a.seed, *a.sample_seeds])):
        parser.error("Invalid batch, checkpoint interval, runtime or seeds")
    return a


def main(argv=None):
    args = parse_args(argv)
    stop = False

    def stopping():
        return stop or (args.queue_root / "STOP").exists()

    def handle(_signum, _frame):
        nonlocal stop
        stop = True

    handlers = {sig: signal.signal(sig, handle) for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGUSR1)}
    try:
        args.queue_root.mkdir(parents=True, exist_ok=True)
        with lock(args.queue_root / ".queue.lock") as fd:
            queue = Queue(args, fd, stopping)
            try:
                return queue.run()
            except (QueueError, ValueError, OSError, KeyError, TypeError) as exc:
                queue.event("error", message=str(exc))
                return 1
    except (QueueError, ValueError, OSError, KeyError, TypeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    sys.exit(main())
