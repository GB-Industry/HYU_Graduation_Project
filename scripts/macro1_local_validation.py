#!/usr/bin/env python3
"""One persistent Macro 1 budget across source-bound local validation campaigns.

No training, paid GPU, migration, push or merge authority. Native execution always
uses the maintained write-ahead campaign runner. Global reservations cover the
gap before its local dispatch is collected, including crashes before launch.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from functools import wraps

from scripts import validate_functional_climbing as campaign

ROOT = campaign.ROOT
LIMITS = dict(native_dispatches=20, expensive_worker_seconds=86400., workers=2,
              process_tree_rss_bytes=4294967296, physical_job_seconds=5400, publication_reserve_s=900)


def utc():
    return datetime.now(timezone.utc).isoformat()


def fingerprint(controller, job):
    protocol = {k: v for k, v in job.items() if k not in ("id", "requires_success", "qualification_scope")}
    protocol["profile"] = {k: v for k, v in protocol["profile"].items() if k != "name"}
    return campaign.value_sha(dict(controller=controller, protocol=protocol))


def synchronized(function):
    @wraps(function)
    def call(self, *args, **kwargs):
        with self.mutex:
            return function(self, *args, **kwargs)
    return call


class MacroBudget:
    def __init__(self, directory, *, clock=time.monotonic, sampler=campaign.tree_rss):
        self.directory = campaign.checked_output(directory)
        self.path = self.directory / "ledger.json"
        self.clock, self.sampler = clock, sampler
        self.ledger = campaign.read_receipt(self.path)
        if self.ledger["limits"] != LIMITS or self.ledger["boot_id"] != campaign.boot_id():
            raise ValueError("Macro limits/boot differ; never create a replacement budget")
        if campaign.file_sha(self.directory / "authorization.md") != self.ledger["authorization_sha256"]:
            raise ValueError("Macro authorization changed")
        self.workers, self.mutex = {}, threading.RLock()
        if self.ledger["active"] is not None:
            interrupted = self.ledger["active"]
            interrupted["conservative_slots"] = max(interrupted.get("conservative_slots", 1),
                sum(e["state"] in ("reserved", "running") for e in interrupted["workers"]))
        self.last = self.ledger.get("last_charge_monotonic_s", self.clock()) if self.ledger["active"] else self.clock()
        self.checkpoint = self.clock()
        self.violation = None

    @classmethod
    def initialize(cls, directory, authorization, observed_utc):
        directory = campaign.checked_output(directory)
        campaign.require_campaign_inactive()
        from scripts.assess_contact_formulation import PROTECTED
        from scripts.preflight_functional_architecture import inventory
        preserved = {}
        for old in PROTECTED:
            ledger = campaign.read_receipt(old / "execution.json")
            if ledger["state"] != "sealed":
                raise ValueError("Previous native campaign is not sealed")
            campaign.verify_seal(old, ledger)
            preserved[str(old)] = inventory(old)
        directory.mkdir(exist_ok=False)
        text = Path(authorization).read_text(encoding="utf-8")
        if not text.strip():
            raise ValueError("Require the complete explicit user authorization")
        (directory / "authorization.md").write_text(text, encoding="utf-8")
        now = time.monotonic()
        observed = datetime.fromisoformat(observed_utc.replace("Z", "+00:00"))
        elapsed = (datetime.now(timezone.utc) - observed).total_seconds()
        if elapsed < 0:
            raise ValueError("Authorization observation is in the future")
        campaign.write_json(directory / "ledger.json", dict(format_version="macro1_autonomous_budget_v1",
            limits=LIMITS, authorization_sha256=campaign.file_sha(directory / "authorization.md"),
            boot_id=campaign.boot_id(), observed_authorization_utc=observed.isoformat(),
            conservative_outer_deadline_monotonic_s=now - elapsed + 86400.,
            expensive_worker_seconds=0., native_spent=0, native_reserved=0, active=None,
            validations=[], state="available", created_utc=utc(), peak_process_tree_rss_bytes=0,
            previous_native_inventories=preserved,
            accounting="Enclosing overhead charged once; each overlapping worker slot charged. Nested episode charges are NOT added. Outer 24 h wall bound is additional and conservative."))
        return cls(directory)

    @synchronized
    def save(self):
        self.ledger["updated_utc"] = utc()
        self.ledger["last_charge_monotonic_s"] = self.last
        campaign.write_json(self.path, self.ledger, exclusive=False)

    @synchronized
    def tick(self):
        now = self.clock()
        if now < self.last:
            raise RuntimeError("Regressed macro monotonic clock")
        active = self.ledger.get("active")
        if active is not None:
            weight = active.get("conservative_slots", max(1, len(self.workers)))
            charge = (now - self.last) * weight
            self.ledger["expensive_worker_seconds"] += charge
            active["charged_worker_seconds"] += charge
        self.last = now

    @synchronized
    def remaining(self):
        self.tick()
        return min(LIMITS["expensive_worker_seconds"] - self.ledger["expensive_worker_seconds"],
                   self.ledger["conservative_outer_deadline_monotonic_s"] - self.clock())

    def sample(self):
        with self.mutex:
            self.tick()
            rss = self.sampler()
            if type(rss) is not int or rss < 0:
                raise RuntimeError("Invalid macro tree RSS observation")
            self.ledger["peak_process_tree_rss_bytes"] = max(self.ledger["peak_process_tree_rss_bytes"], rss)
            if rss > LIMITS["process_tree_rss_bytes"]:
                self.violation = self.violation or "MACRO_PROCESS_TREE_RSS_LIMIT"
            if self.remaining() <= 0:
                self.violation = self.violation or "MACRO_CUMULATIVE_EXPENSIVE_TIME_LIMIT"
            if len(self.workers) > LIMITS["workers"]:
                self.violation = self.violation or "MACRO_WORKER_LIMIT"
            if self.violation:
                raise RuntimeError(self.violation)
            if self.clock() - self.checkpoint >= 2.:
                self.checkpoint = self.clock()
                self.save()
            return rss

    @synchronized
    def begin(self, kind, identity, reserve, rationale, *, conservative_slots=None):
        if self.ledger["active"] is not None:
            raise ValueError("An earlier validation remains active/uncertain; reconcile it, never reset it")
        if not rationale.strip():
            raise ValueError("Every validation needs an engineering rationale")
        if self.remaining() <= LIMITS["publication_reserve_s"]:
            raise ValueError("Macro time exhausted; publication reserve only")
        if self.ledger["native_spent"] + self.ledger["native_reserved"] + reserve > LIMITS["native_dispatches"]:
            raise ValueError("Macro dispatch allowance exhausted")
        if reserve < 0 or type(reserve) is not int:
            raise ValueError("Invalid native reservation")
        if any(identity == r["identity"] for r in self.ledger["validations"]):
            raise ValueError("Duplicate validation identity; never retry spent work")
        self.last = self.clock()
        self.ledger["native_reserved"] += reserve
        self.ledger["active"] = dict(index=len(self.ledger["validations"]) + 1, kind=kind, identity=identity,
            native_reservation=reserve, rationale=rationale, started_monotonic_s=self.last,
            started_utc=utc(), charged_worker_seconds=0., workers=[],
            producer_git=(campaign.committed_producer() if kind == "native_campaign" else
                subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()),
            sources_sha256=campaign.source_hashes(), executor_sha256=campaign.file_sha(__file__))
        if conservative_slots is not None:
            self.ledger["active"]["conservative_slots"] = conservative_slots
        self.save()

    def launch(self, kind, request):
        with self.mutex:
            self.sample()
            if len(self.workers) >= 2:
                raise ValueError("Macro worker slots exhausted")
            entry = dict(kind=kind, request=str(request), started_monotonic_s=self.clock(), state="reserved")
            token = str(len(self.ledger["active"]["workers"]))
            self.workers[token] = entry
            self.ledger["active"]["workers"].append(entry)
            self.save()
            try:
                process = campaign.launch_worker(kind, request)
                entry.update(pid=process.pid, state="running")
                self.save()
                return process
            except BaseException:
                self.tick()
                entry.update(state="spawn_failed", ended_monotonic_s=self.clock())
                self.workers.pop(token)
                self.save()
                raise

    def cleanup(self, process):
        campaign.stop_worker(process)
        with self.mutex:
            self.tick()
            token = next(k for k, e in self.workers.items() if e.get("pid") == process.pid)
            self.workers[token].update(state="collected", ended_monotonic_s=self.clock(), returncode=process.returncode)
            self.workers.pop(token)
            self.save()

    def finish(self, *, spent, status, evidence=None):
        with self.mutex:
            self.tick()
            active = self.ledger["active"]
            if self.workers:
                raise ValueError("Cannot finish with uncollected workers")
            if not 0 <= spent <= active["native_reservation"]:
                raise ValueError("Native spend exceeds reservation")
            self.ledger["native_reserved"] -= active["native_reservation"]
            self.ledger["native_spent"] += spent
            active.update(ended_utc=utc(), ended_monotonic_s=self.clock(), status=status,
                          native_spent=spent, evidence=evidence, violation=self.violation)
            self.ledger["validations"].append(active)
            self.ledger["active"] = None
            self.ledger["state"] = "exhausted" if self.remaining() <= 0 or self.ledger["native_spent"] >= 20 else "available"
            self.save()
            folder = self.directory / "validation-receipts"
            folder.mkdir(exist_ok=True)
            campaign.write_json(folder / f"{active['index']:04d}.json", active)


def native(budget, directory, jobs, rationale):
    directory = campaign.checked_output(directory)
    manifest = campaign.verify_manifest(directory)
    previous = campaign.read_receipt(directory / "execution.json") if (directory / "execution.json").exists() else None
    if previous is not None:
        campaign.verify_seal(directory, previous)
    configured = {j["id"]: j for j in manifest["config"]["jobs"]}
    fresh = [k for k in jobs if previous is None or k not in previous["attempts"]]
    if len(fresh) != len(jobs) or not jobs or len(set(jobs)) != len(jobs):
        raise ValueError("Select fresh distinct jobs only; never dispatch spent IDs again")
    signatures = [fingerprint(manifest["controller_source_sha256"], configured[k]) for k in jobs]
    used = {s for r in budget.ledger["validations"] for s in r.get("spent_fingerprints", r.get("fingerprints", ()))
            if r.get("native_spent", 0)}
    if used.intersection(signatures):
        raise ValueError("Equivalent same-controller experiment already spent")
    identity = campaign.value_sha(dict(root=str(directory), jobs=jobs, manifest=campaign.file_sha(directory / "manifest.json")))
    budget.begin("native_campaign", identity, len(jobs), rationale)
    budget.ledger["active"].update(campaign=str(directory), jobs=jobs, fingerprints=signatures,
        controller_source_sha256=manifest["controller_source_sha256"], manifest_sha256=campaign.file_sha(directory / "manifest.json"))
    approval = directory / "macro-approval.json"
    if not approval.exists():
        value = dict(format_version="functional_climbing_approval_v1",
            campaign_id=manifest["campaign_id"], manifest_sha256=campaign.file_sha(directory / "manifest.json"),
            limits=manifest["config"]["limits"], native_authorized=True, training_authorized=False,
            controller_revisions_authorized=False, max_refinement_attempts=0,
            user_authorization_text=(budget.directory / "authorization.md").read_text() +
                "\nDerived internal campaign under the single persistent 20-dispatch / 24-hour macro ledger: " + str(budget.path))
        # The maintained approval schema deliberately has no receipt checksum field.
        with approval.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
    budget.ledger["active"]["approval_sha256"] = campaign.file_sha(approval)
    budget.save()
    before = set(previous["attempts"]) if previous is not None else set()
    ok, error = False, None
    try:
        ok = campaign.run_campaign(directory, approval, authorize_native=True, selected=jobs,
            rss_sampler=budget.sample, launcher=budget.launch, cleanup=budget.cleanup)
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        local = campaign.read_receipt(directory / "execution.json") if (directory / "execution.json").exists() else None
        actual = len(set(local["attempts"]) - before) if local is not None else 0
        sealed = False
        if local is not None and local["state"] == "sealed":
            campaign.verify_seal(directory, local)
            sealed = True
        spent = actual if sealed else len(jobs)
        budget.ledger["active"]["spent_fingerprints"] = ([s for key, s in zip(jobs, signatures)
            if key in local["attempts"] and key not in before] if sealed else signatures)
        budget.finish(spent=spent, status="sealed" if sealed else "uncertain_or_failed_closed",
            evidence=dict(campaign=str(directory), local_ledger_sha256=campaign.file_sha(directory / "execution.json") if local else None,
                runner_ok=ok, error=error, known_local_attempts=actual, unused_reservation_released_only_with_seal=sealed))
    return ok


def check(budget, command, rationale, timeout):
    allowed = (str(ROOT / "scripts/run_reliability_tests.py"), str(ROOT / "scripts/verify_dynamics_control.py"))
    if not (len(command) >= 3 and command[:2] == [str(campaign.RUNTIME), "-B"] and (
            str(Path(command[2]).absolute()) in allowed or command[2:] == ["-m", "unittest", "tests.test_macro1_local_validation"])):
        raise ValueError("Only registered nonphysical checks are admitted here; physical work uses --native")
    budget.begin("nonphysical_check", campaign.value_sha(dict(command=command, source=campaign.source_hashes())),
                 0, rationale, conservative_slots=2)
    log = budget.directory / f"check-{budget.ledger['active']['index']:04d}.log"
    process = None
    reason = None
    started = time.monotonic()
    try:
        with log.open("x") as stream:
            process = subprocess.Popen(command, cwd=ROOT, env=os.environ, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            budget.ledger["active"]["pid"] = process.pid
            budget.save()
            while process.poll() is None:
                budget.sample()
                if time.monotonic() - started >= timeout:
                    raise RuntimeError("Nonphysical validation timeout")
                time.sleep(.05)
    except BaseException as error:
        reason = f"{type(error).__name__}: {error}"
    finally:
        if process is not None:
            campaign.stop_worker(process)
        budget.finish(spent=0, status="passed" if process is not None and process.returncode == 0 and reason is None else "failed",
            evidence=dict(command=command, log=str(log), returncode=process.returncode if process else None, error=reason))
    return process is not None and process.returncode == 0 and reason is None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group(required=True)
    for name in ("init", "native", "check", "status", "recover"):
        modes.add_argument("--" + name, action="store_true")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--authorization", type=Path)
    p.add_argument("--observed-utc")
    p.add_argument("--campaign", type=Path)
    p.add_argument("--jobs", nargs="+")
    p.add_argument("--rationale", default="")
    p.add_argument("--timeout-s", type=float, default=1800.)
    p.add_argument("command", nargs=argparse.REMAINDER)
    a = p.parse_args()
    if a.init:
        MacroBudget.initialize(a.root, a.authorization, a.observed_utc)
        return 0
    budget = MacroBudget(a.root)
    if a.status:
        print(json.dumps(budget.ledger, indent=2))
        return 0
    lock = budget.directory / "validation.lock"
    with lock.open("x"):
        pass
    stopped = threading.Event()
    def watchdog():
        while not stopped.wait(.05):
            try:
                budget.sample()
            except BaseException:
                # The main runner owns final cleanup/accounting. Interrupt it,
                # and kill only its recorded worker process groups.
                for entry in list(budget.workers.values()):
                    if entry.get("pid"):
                        try:
                            os.killpg(entry["pid"], signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                os.kill(os.getpid(), signal.SIGINT)
                return
    watcher = threading.Thread(target=watchdog, daemon=True)
    try:
        if a.recover:
            campaign.require_campaign_inactive()
            active = budget.ledger["active"]
            if active is None:
                raise ValueError("No interrupted validation to reconcile")
            for entry in active["workers"] + ([active] if "pid" in active else []):
                pid = entry.get("pid")
                if pid and Path(f"/proc/{pid}/cmdline").exists():
                    raise ValueError("Recorded validation PID still exists; independently inspect/stop it before recovery")
            local = Path(active["campaign"]) if "campaign" in active else None
            spent = active["native_reservation"]
            if local and (local / "execution.json").exists():
                observed = campaign.read_receipt(local / "execution.json")
                if observed["state"] == "sealed":
                    campaign.verify_seal(local, observed)
                    spent = len(set(observed["attempts"]) & set(active["jobs"]))
            budget.finish(spent=spent, status="interrupted_reconciled_conservatively",
                evidence=dict(recovery_rationale=a.rationale, no_active_workers=True))
            return 0
        watcher.start()
        return 0 if (native(budget, a.campaign, a.jobs, a.rationale) if a.native else
            check(budget, a.command[1:] if a.command[:1] == ["--"] else a.command, a.rationale, a.timeout_s)) else 1
    finally:
        stopped.set()
        if watcher.is_alive():
            watcher.join(timeout=2.)
        lock.unlink()


if __name__ == "__main__":
    raise SystemExit(main())
