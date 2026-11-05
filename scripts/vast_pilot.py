#!/usr/bin/env python3
"""Proposal-only Vast pilot planning and explicitly approved decommissioning.

Stdlib only. Never rents, starts, trains, uploads, discovers credentials, or
creates approval. Live provider control is deliberately separate from training.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import sqlite3
import stat
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "configs/macro2_vast_pilot_plan_v1.json"
API = "https://console.vast.ai"
QUOTE_MAX_AGE_S = 900
HTTP_TIMEOUT_S = 5


def utc(value):
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.utcoffset() is None:
        raise ValueError("Require timezone-aware UTC timestamps")
    return result.timestamp()


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def number(value, name, minimum=0):
    if type(value) not in (int, float) or not math.isfinite(value) or value < minimum:
        raise ValueError("Require a finite nonnegative value: " + name)
    return value


def digest(value):
    if not isinstance(value, str) or not re.fullmatch("[a-f0-9]{64}", value):
        raise ValueError("Require a SHA256 digest")
    return value


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("Provider redirect refused")


def http_json(method, url, token=None, data=None):
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or parsed.netloc != "console.vast.ai" or parsed.fragment:
        raise ValueError("Require the fixed HTTPS provider host")
    if token is None:
        if method != "GET" or parsed.path != "/api/v0/bundles/":
            raise ValueError("Only public quote GET is unauthenticated")
    elif parsed.query or not re.fullmatch(r"/api/v0/instances/[1-9][0-9]*/", parsed.path):
        raise ValueError("Only exact-instance lifecycle endpoints are allowed")
    if method not in ("GET", "PUT", "DELETE") or (method == "PUT" and data != {"state": "stopped"}):
        raise ValueError("Only inspection, stop and destroy are supported")
    if method != "PUT" and data is not None:
        raise ValueError("GET and DELETE do not accept request bodies")
    headers = {"Accept": "application/json"}
    if token is not None:
        headers["Authorization"] = "Bearer " + token
    body = None if data is None else json.dumps(data, allow_nan=False).encode("ascii")
    if body is not None:
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=body, headers=headers, method=method)
    # Do not inherit proxy credentials or follow a redirect with a bearer header.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    try:
        with opener.open(request, timeout=HTTP_TIMEOUT_S) as response:
            payload = response.read(2 * 1024**2 + 1)
            if len(payload) > 2 * 1024**2:
                raise ValueError("Provider response too large")
            result = json.loads(payload)
            if not isinstance(result, dict):
                raise ValueError("Invalid provider response")
            return result
    except urllib.error.HTTPError as exc:
        if exc.code == 404 and method == "GET" and token is not None:
            return None
        raise RuntimeError("Provider HTTP failure (status %d)" % exc.code) from None
    except (OSError, urllib.error.URLError, ValueError):
        raise RuntimeError("Provider request failed; response and credentials withheld") from None


def refresh_quote(plan, request=http_json, now=None):
    selected, limits = plan["selected_offer"], plan["limits"]
    query = dict(gpu_name={"eq": plan["selected_gpu_model"]}, machine_id={"eq": selected["machine_id"]},
        num_gpus={"eq": 1}, rentable={"eq": True}, rented={"eq": False}, verified={"eq": True},
        allocated_storage=limits["disk_gb"], type="ondemand", limit=100)
    url = API + "/api/v0/bundles/?" + urllib.parse.urlencode({"q": json.dumps(query, separators=(",", ":"))})
    response = request("GET", url)
    offers = [o for o in response.get("offers", []) if o.get("id") == selected["offer_id"]]
    if len(offers) != 1:
        raise ValueError("Exact selected offer unavailable; never silently substitute another offer")
    offer = offers[0]
    if (offer.get("gpu_name") != plan["selected_gpu_model"] or offer.get("machine_id") != selected["machine_id"]
            or offer.get("num_gpus") != 1 or offer.get("rentable") is not True
            or offer.get("rented") is not False or offer.get("verification") != "verified"):
        raise ValueError("Public quote identity/availability mismatch")
    fields = dict(offer_id="id", machine_id="machine_id", host_id="host_id", gpu_name="gpu_name",
        num_gpus="num_gpus", gpu_ram_mb="gpu_ram", cpu_name="cpu_name", cpu_cores_effective="cpu_cores_effective",
        cpu_ram_mb="cpu_ram", disk_name="disk_name", disk_available_gb="disk_space",
        gpu_usd_per_hour="dph_base", active_disk_usd_per_hour="storage_total_cost", total_usd_per_hour="dph_total",
        storage_usd_per_gb_month="storage_cost", download_usd_per_gb="inet_down_cost", upload_usd_per_gb="inet_up_cost")
    quote = {key: offer.get(value) if key=="host_id" else offer[value] for key, value in fields.items()}
    quote.update(allocated_disk_gb=limits["disk_gb"], verification="verified", rentable=True, rented=False,
        retrieved_at_utc=datetime.fromtimestamp(time.time() if now is None else now, timezone.utc).isoformat(),
        source_url=url, source_kind="public_unauthenticated_get", unknown=list(selected["unknown"]))
    if quote.get("host_id") is not None:
        quote["unknown"] = [name for name in quote["unknown"] if name != "host_id"]
    elif "host_id" not in quote["unknown"]:
        quote["unknown"].append("host_id")
    quote_check(plan, quote,require_control_identity=False)
    return quote


def quote_check(plan, quote,*,require_control_identity=True):
    for name in (("offer_id","machine_id","host_id","num_gpus") if require_control_identity else
                 ("offer_id","machine_id","num_gpus")):
        if type(quote.get(name)) is not int or quote[name] <= 0:
            raise ValueError("Missing exact quote identity: " + name)
    if (quote["offer_id"] != plan["selected_offer"]["offer_id"]
            or quote["machine_id"] != plan["selected_offer"]["machine_id"]
            or quote.get("gpu_name") != plan["selected_gpu_model"] or quote["num_gpus"] != 1
            or quote.get("verification") != "verified" or quote.get("rentable") is not True
            or quote.get("rented") is not False):
        raise ValueError("Quote is not the selected verified single-GPU offer")
    for name in ("gpu_ram_mb", "cpu_cores_effective", "cpu_ram_mb", "disk_available_gb", "allocated_disk_gb",
            "gpu_usd_per_hour", "active_disk_usd_per_hour", "total_usd_per_hour", "storage_usd_per_gb_month",
            "download_usd_per_gb", "upload_usd_per_gb"):
        number(quote.get(name), name)
    disk = quote["allocated_disk_gb"]
    if (quote["gpu_ram_mb"] < plan["minimum_gpu_ram_mb"] or quote["cpu_cores_effective"] < 1
            or quote["cpu_ram_mb"] < 8192 or disk != plan["limits"]["disk_gb"] or quote["disk_available_gb"] < disk
            or quote["gpu_usd_per_hour"] <= 0 or quote["total_usd_per_hour"] <= 0
            or not quote.get("cpu_name") or not quote.get("disk_name")):
        raise ValueError("Quote lacks required VRAM/CPU/RAM/disk capacity")
    expected = quote["gpu_usd_per_hour"] + quote["active_disk_usd_per_hour"]
    if (abs(expected - quote["total_usd_per_hour"]) > 1e-8
            or abs(disk * quote["storage_usd_per_gb_month"] / 720 - quote["active_disk_usd_per_hour"]) > 1e-8
            or expected > plan["limits"]["max_hourly_usd"]):
        raise ValueError("GPU plus allocated disk price is inconsistent or exceeds the hourly ceiling")
    source = urllib.parse.urlsplit(quote.get("source_url", ""))
    if (source.scheme != "https" or source.netloc != "console.vast.ai" or source.path != "/api/v0/bundles/"
            or quote.get("source_kind") != "public_unauthenticated_get"):
        raise ValueError("Require public quote provenance")
    query = urllib.parse.parse_qs(source.query)
    if set(query) != {"q"} or len(query["q"]) != 1 or source.fragment:
        raise ValueError("Quote provenance must be an unauthenticated listing query")
    filters = json.loads(query["q"][0])
    if (filters.get("type") != "ondemand" or filters.get("allocated_storage") != disk
            or filters.get("gpu_name") != {"eq": quote["gpu_name"]}
            or filters.get("machine_id") != {"eq": quote["machine_id"]}
            or filters.get("num_gpus") != {"eq": 1}):
        raise ValueError("Quote URL does not bind the selected on-demand hardware/disk")
    utc(quote["retrieved_at_utc"])


def finance(plan, quote, verified=None, limits=None):
    limits = plan["limits"] if limits is None else limits
    active = limits["max_running_s"] / 3600 * quote["total_usd_per_hour"]
    traffic = limits["download_gb"] * quote["download_usd_per_gb"] + limits["upload_gb"] * quote["upload_usd_per_gb"]
    result = dict(gpu_and_active_disk_usd=active, bandwidth_usd=traffic, known_subtotal_usd=active + traffic,
        all_in_verified=False, bounded_schedule_worst_case_usd=None,
        warning="Provider uptime includes idle/setup. Failure retention or provider/API outages can exceed this schedule.")
    if verified is not None:
        if (verified.get("verified") is not True or not isinstance(verified.get("evidence"), str)
                or not verified["evidence"].strip()):
            raise ValueError("Tax, payment/platform fees and stopped storage require explicit verified evidence")
        values = {k: number(verified.get(k), k) for k in ("tax_rate", "payment_fee_usd",
            "additional_platform_fee_usd", "stopped_storage_usd_per_gb_hour")}
        stopped = limits["disk_gb"] * limits["max_stopped_transition_s"] / 3600 * values["stopped_storage_usd_per_gb_hour"]
        total = (active + traffic + stopped + values["additional_platform_fee_usd"]) * (1 + values["tax_rate"]) + values["payment_fee_usd"]
        if not math.isfinite(total) or total > limits["max_total_cost_usd"] or total > 7:
            raise ValueError("Bounded schedule worst-case total exceeds the approved $7 ceiling")
        if quote["total_usd_per_hour"] * (1 + values["tax_rate"]) > limits["max_hourly_usd"]:
            raise ValueError("Tax-adjusted GPU plus disk exceeds the hourly planning ceiling")
        result.update(all_in_verified=True, stopped_transition_usd=stopped, bounded_schedule_worst_case_usd=total)
    return result


def validate_grant(plan, grant, instance_id, action="finalize", now=None):
    now = time.time() if now is None else now
    if action not in ("finalize", "stop", "destroy"):
        raise ValueError("Only finalization and decommissioning actions are permitted")
    if (grant.get("schema") != "boulder_vast_pilot_lifecycle_v1" or grant.get("kind") != "paid_gpu"
            or grant.get("provider") != "vast.ai" or grant.get("currency") != "USD"
            or grant.get("status") != "approved" or grant.get("unit_test_only", False) is not False
            or grant.get("approval", {}).get("by") != "user" or grant["approval"].get("approved") is not True
            or grant.get("actions") != ["pull", "stop", "destroy"]
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", grant.get("grant_id", ""))):
        raise ValueError("Require a separate explicit user-approved paid lifecycle grant, never a proposal")
    if grant.get("plan_sha256") != sha(PLAN):
        raise ValueError("Grant does not bind the current proposal bytes")
    approved, expires = utc(grant["approved_at_utc"]), utc(grant["expires_at_utc"])
    quote = grant["quote"]
    quote_check(plan, quote)
    if not 0 <= approved - utc(quote["retrieved_at_utc"]) <= QUOTE_MAX_AGE_S or not approved <= now or expires <= approved:
        raise ValueError("Quote must be freshly retrieved before signoff; invalid approval times")
    limits = grant["limits"]
    for name in ("max_running_s", "max_stopped_transition_s", "cleanup_reserve_s", "disk_gb", "download_gb", "upload_gb",
            "max_hourly_usd", "max_total_cost_usd"):
        value = number(limits.get(name), name)
        if value > plan["limits"][name]:
            raise ValueError("Grant exceeds proposal envelope: " + name)
    if limits["max_hourly_usd"] > .25 or limits["max_total_cost_usd"] > 7 or limits["max_running_s"] > 79200:
        raise ValueError("Hard pilot financial/time ceiling exceeded")
    if (limits["cleanup_reserve_s"] < 900 or limits["max_stopped_transition_s"] < 60
            or limits["disk_gb"] != quote["allocated_disk_gb"] or limits["max_running_s"] < limits["cleanup_reserve_s"]
            or type(limits.get("planned_stopped_s")) is not int or limits["planned_stopped_s"] != 0):
        raise ValueError("Require zero planned stopped retention and bounded, funded cleanup transitions")
    finance(plan, quote, grant["finance_verification"], limits)
    instance = grant["instance"]
    if set(instance) != {"id", "machine_id", "host_id", "gpu_name", "gpu_ram", "num_gpus", "disk_space", "label", "start_date"}:
        raise ValueError("Require exactly the documented instance identity bindings")
    if type(instance_id) is not int or instance_id <= 0 or instance.get("id") != instance_id:
        raise ValueError("CLI instance ID must exactly match the approved instance")
    for key in ("id", "machine_id", "host_id", "num_gpus"):
        if type(instance.get(key)) is not int or instance[key] <= 0:
            raise ValueError("Instance identity requires positive integers")
    if (instance.get("machine_id") != quote["machine_id"] or instance.get("host_id") != quote["host_id"]
            or instance.get("gpu_name") != quote["gpu_name"] or instance.get("gpu_ram") != quote["gpu_ram_mb"]
            or instance.get("num_gpus") != 1 or instance.get("disk_space") != limits["disk_gb"]
            or not re.fullmatch(r"boulder:" + re.escape(grant["grant_id"]) + r":[a-f0-9]{32}", instance.get("label", ""))):
        raise ValueError("Grant must bind machine, host, model, VRAM, disk and a unique ownership label")
    started = number(instance.get("start_date"), "instance.start_date", 1)
    schedule = grant["schedule"]
    retrieve, stop, destroy = (utc(schedule[k]) for k in ("retrieve_by_utc", "stop_by_utc", "destroy_by_utc"))
    if (not started <= approved <= retrieve <= stop - limits["cleanup_reserve_s"]
            or not stop < destroy <= expires or stop - started > limits["max_running_s"]
            or destroy - stop > limits["max_stopped_transition_s"]):
        raise ValueError("Deadlines do not fit the funded provider uptime/cleanup envelope")
    watchdog = grant["watchdog"]
    if watchdog.get("independently_armed_by_operator") is not True:
        raise ValueError("An independent operator-side deadline watchdog must already be armed")
    for key in ("stop_timer", "destroy_timer"):
        if watchdog.get(key) != "boulder-vast-" + key.removesuffix("_timer") + "-" + grant["grant_id"] + ".timer":
            raise ValueError("Require explicit independent user timer unit names")
    artifact = grant["artifact"]
    digest(artifact["training_grant_sha256"]); digest(artifact["known_hosts_sha256"])
    if (artifact.get("remote_account_closed_by_operator") is not True
            or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*@[A-Za-z0-9][A-Za-z0-9.-]*", artifact.get("ssh_host", ""))
            or type(artifact.get("ssh_port")) is not int or not 1 <= artifact["ssh_port"] <= 65535
            or not re.fullmatch(r"/artifacts/[A-Za-z0-9_-]+", artifact.get("source", ""))):
        raise ValueError("Require a closed approved account, exact SSH endpoint and allowlisted source path")
    interpreter = PurePosixPath(artifact.get("remote_python", ""))
    if (not interpreter.is_absolute() or ".." in interpreter.parts
            or not re.fullmatch(r"/[A-Za-z0-9_./-]+/bin/python(?:3(?:\.12)?)?", str(interpreter))):
        raise ValueError("Require the explicit approved remote Python 3.12.13 interpreter")
    for key in ("destination", "known_hosts", "identity_file"):
        if not Path(artifact[key]).is_absolute() or ".." in Path(artifact[key]).parts:
            raise ValueError("Require explicit canonical artifact and SSH paths")
    directory = destination_path(grant)
    if action == "finalize" and (directory.exists() or receipt_path(grant).exists() or not directory.parent.is_dir()):
        raise ValueError("Retrieval requires a new snapshot and receipt under an existing output parent")
    if action == "finalize" and (now > retrieve or now >= expires):
        raise ValueError("Retrieval deadline elapsed; use the approved stop-only recovery action")
    # Expired grants remain valid ONLY for decommissioning this exact instance.
    return grant


def credential(path):
    path = Path(path)
    if not path.is_absolute() or path != path.resolve():
        raise ValueError("Require an explicit canonical credential file")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK)
    with os.fdopen(fd, "r", encoding="ascii") as stream:
        mode = os.fstat(stream.fileno())
        if (not stat.S_ISREG(mode.st_mode) or stat.S_IMODE(mode.st_mode) != 0o600
                or mode.st_uid != os.getuid() or mode.st_nlink != 1):
            raise ValueError("Credential must be a caller-owned regular mode-0600 file")
        token = stream.read(1025).strip()
    if not re.fullmatch(r"[A-Za-z0-9_.-]{16,512}", token):
        raise ValueError("Invalid credential format; contents withheld")
    return token


def match_instance(instance, grant, prices=False):
    if not isinstance(instance, dict):
        raise ValueError("Approved instance not found")
    for key, value in grant["instance"].items():
        if key not in ("id", "machine_id", "host_id", "gpu_name", "gpu_ram", "num_gpus", "disk_space", "label", "start_date"):
            raise ValueError("Unknown identity binding")
        if instance.get(key) != value or type(instance.get(key)) is bool:
            raise ValueError("Provider instance identity mismatch: " + key)
    if instance.get("is_bid") is not False:
        raise ValueError("Only the approved on-demand instance can be controlled")
    if prices:
        quote = grant["quote"]
        for key, field in (("dph_base", "gpu_usd_per_hour"), ("storage_total_cost", "active_disk_usd_per_hour"),
                ("dph_total", "total_usd_per_hour"), ("inet_down_cost", "download_usd_per_gb"),
                ("inet_up_cost", "upload_usd_per_gb"), ("storage_cost", "storage_usd_per_gb_month")):
            if abs(number(instance.get(key), key) - quote[field]) > 1e-8:
                raise ValueError("Approved instance price changed: " + key)
        artifact = grant["artifact"]
        if instance.get("ssh_host") != artifact["ssh_host"].split("@", 1)[1] or instance.get("ssh_port") != artifact["ssh_port"]:
            raise ValueError("Provider SSH endpoint differs from approved host-key binding")


class Provider:
    def __init__(self, plan, grant, instance_id, key_file, action="finalize", request=http_json, now=None):
        validate_grant(plan, grant, instance_id, action, now)
        self.plan = json.loads(json.dumps(plan, allow_nan=False))
        self.grant = json.loads(json.dumps(grant, allow_nan=False))
        self.url = API + "/api/v0/instances/%d/" % instance_id
        self.request, self.token = request, credential(key_file)

    def get_instance(self):
        response = self.request("GET", self.url, token=self.token)
        if response is None:
            return None
        instance = response.get("instances")
        if not isinstance(instance, dict):
            raise ValueError("Provider returned an invalid instance envelope")
        return instance

    def stop(self):
        validate_grant(self.plan, self.grant, self.grant["instance"]["id"], "stop")
        match_instance(self.get_instance(), self.grant)
        if self.request("PUT", self.url, token=self.token, data={"state": "stopped"}).get("success") is not True:
            raise RuntimeError("Provider did not acknowledge stop")

    def destroy(self):
        validate_grant(self.plan, self.grant, self.grant["instance"]["id"], "destroy")
        verify_retrieval(self.grant)
        instance = self.get_instance()
        match_instance(instance, self.grant)
        if instance.get("actual_status") not in ("stopped", "exited") or instance.get("intended_status") != "stopped":
            raise ValueError("Destroy requires verified stopped state")
        if self.request("DELETE", self.url, token=self.token).get("success") is not True:
            raise RuntimeError("Provider did not acknowledge destroy")


def stop_owned(provider, grant, sleep=time.sleep):
    for _ in range(3):
        try:
            # Identity errors are not retried; network/acknowledgement failures are.
            match_instance(provider.get_instance(), grant)
            provider.stop()
            for _ in range(3):
                current = provider.get_instance()
                match_instance(current, grant)
                if current.get("actual_status") in ("stopped", "exited") and current.get("intended_status") == "stopped":
                    return True
                sleep(2)
        except (OSError, RuntimeError):
            sleep(2)
    return False


REMOTE_CLOSED = r"""
import hashlib,json,os,pathlib,sqlite3,sys
if sys.version_info[:3]!=(3,12,13): raise ValueError('Approved Python 3.12.13 required')
p=pathlib.Path(sys.argv[1]); expected=sys.argv[2]; ledger=p/'ledger.sqlite3'
if p!=p.resolve() or any(pathlib.Path(str(ledger)+s).exists() for s in ('-wal','-journal')): raise ValueError('Unsealed account')
with sqlite3.connect(ledger.as_uri()+'?mode=ro',uri=True) as db:
    rows=[json.loads(r[0]) for r in db.execute('SELECT payload FROM jobs')]
    authority=db.execute("SELECT value FROM metadata WHERE key='authorization_sha256'").fetchone()
if authority!=(expected,) or not rows or any(j['state'] not in ('succeeded','failed','cancelled','uncertain') or j['authorization_sha256']!=expected for j in rows): raise ValueError('Account not closed/bound')
groups={j[k] for j in rows for k in ('pid','watchdog_pid') if j.get(k)}
tokens={j['id'].encode() for j in rows}
for proc in pathlib.Path('/proc').iterdir():
    if not proc.name.isdigit(): continue
    try:
        fields=(proc/'stat').read_text().rsplit(')',1)[1].split()
        if fields[0]=='Z': continue
        env=(proc/'environ').read_bytes().split(b'\0')
        if int(fields[2]) in groups or any(b'MACRO2_ACTIVE_JOB_TOKEN='+t in env for t in tokens): raise ValueError('Owned process still alive')
    except (FileNotFoundError,ProcessLookupError): pass
with ledger.open('rb') as f: hashed=hashlib.file_digest(f,'sha256').hexdigest()
size=0
for file in p.rglob('*'):
    if file.is_symlink(): raise ValueError('Aliased account file')
    if file.is_file(): size+=file.stat().st_size
if size>int(sys.argv[3]): raise ValueError('Snapshot exceeds funded transfer allowance')
print(json.dumps({'ledger_sha256':hashed,'jobs':len(rows),'bytes':size}))
"""


def destination_path(grant):
    directory = Path(grant["artifact"]["destination"])
    protected = ("macro2", "macro2-active-v2", "macro2-followup-v1", "macro2-video-export-v1", "macro2-gpu-v1")
    if (directory != directory.resolve() or directory == ROOT / "outputs"
            or not directory.is_relative_to(ROOT / "outputs")
            or any(directory.is_relative_to(ROOT / "outputs" / name) for name in protected)):
        raise ValueError("Snapshot destination is outside the approved new output tree")
    return directory


def verify_local(grant):
    from scripts.sync_gpu_artifacts import verify_snapshot
    artifact = grant["artifact"]
    directory = destination_path(grant)
    summary = verify_snapshot(directory)
    with sqlite3.connect((directory / "ledger.sqlite3").as_uri() + "?mode=ro&immutable=1", uri=True) as db:
        authority = db.execute("SELECT value FROM metadata WHERE key='authorization_sha256'").fetchone()
        jobs = [json.loads(row[0]) for row in db.execute("SELECT payload FROM jobs")]
    if (authority != (artifact["training_grant_sha256"],) or summary["verified_files"] == 0
            or any(j.get("authorization_sha256") != authority[0] or j.get("output") != artifact["source"] + "/" + j["id"] for j in jobs)):
        raise ValueError("Snapshot does not bind the approved whole training account")
    return summary


def ssh_files(grant):
    artifact = grant["artifact"]
    known = Path(artifact["known_hosts"])
    if (known != known.resolve() or not known.is_file() or known.stat().st_mode & 0o022
            or sha(known) != artifact["known_hosts_sha256"]):
        raise ValueError("Verified known_hosts bytes changed or are missing")
    key = Path(artifact["identity_file"])
    if (key != key.resolve() or not key.is_file() or stat.S_IMODE(key.stat().st_mode) != 0o600
            or key.stat().st_uid != os.getuid() or key.stat().st_nlink != 1):
        raise ValueError("Require the explicit approved mode-0600 SSH identity")
    return known, key


def receipt_path(grant):
    directory = destination_path(grant)
    return directory.parent / (directory.name + ".retrieval.json")


def verify_retrieval(grant, require_stopped=True):
    verify_local(grant)
    path = receipt_path(grant)
    if path != path.resolve() or not path.is_file():
        raise ValueError("Missing canonical retrieval receipt")
    receipt = json.loads(path.read_text())
    if (receipt.get("grant_sha256") != hashlib.sha256(json.dumps(grant, sort_keys=True, allow_nan=False).encode()).hexdigest()
            or receipt.get("instance") != grant["instance"]
            or receipt.get("ledger_sha256") != sha(destination_path(grant) / "ledger.sqlite3")
            or require_stopped and receipt.get("stopped_verified") is not True):
        raise ValueError("Retrieval receipt is stale, unbound or not stopped")
    return receipt


def mark_stopped(grant):
    receipt = verify_retrieval(grant, require_stopped=False)
    receipt["stopped_verified"] = True
    with receipt_path(grant).open("w", encoding="ascii") as stream:
        json.dump(receipt, stream, sort_keys=True, allow_nan=False)


def pull_snapshot(grant, now=time.time, run=subprocess.run):
    from scripts.sync_gpu_artifacts import pull_command
    artifact = grant["artifact"]
    known, key = ssh_files(grant)
    if receipt_path(grant).exists():
        raise ValueError("Retrieval receipt already exists; never reuse an old snapshot")
    ssh = ["ssh", "-F", "/dev/null", "-p", str(artifact["ssh_port"]), "-i", str(key),
        "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
        "-o", "UserKnownHostsFile=" + str(known), "-o", "ConnectTimeout=10"]
    command = pull_command(artifact["ssh_host"], artifact["source"], artifact["destination"], known, execute=True)
    command[command.index("-e") + 1] = shlex.join(ssh)
    remote = ssh + [artifact["ssh_host"], shlex.join([artifact["remote_python"], "-I", "-c", REMOTE_CLOSED,
        artifact["source"], artifact["training_grant_sha256"], str(int(grant["limits"]["upload_gb"] * 1024**3 * .9))])]
    def closed():
        result = run(remote, check=True, capture_output=True, text=True, timeout=30)
        proof = json.loads(result.stdout)
        digest(proof["ledger_sha256"])
        return proof
    before = closed()
    remaining = utc(grant["schedule"]["stop_by_utc"]) - now() - 120
    if remaining < 600:
        raise ValueError("Insufficient provider cleanup reserve for artifact retrieval")
    run(command, check=True, capture_output=True, timeout=600)
    summary = verify_local(grant)
    after = closed()
    if before != after or sha(Path(artifact["destination"]) / "ledger.sqlite3") != before["ledger_sha256"]:
        raise ValueError("Remote ledger changed during retrieval or snapshot is incomplete")
    receipt = dict(grant_sha256=hashlib.sha256(json.dumps(grant, sort_keys=True, allow_nan=False).encode()).hexdigest(),
        instance=grant["instance"], ledger_sha256=before["ledger_sha256"], stopped_verified=False,
        retrieved_at_utc=datetime.fromtimestamp(now(), timezone.utc).isoformat())
    with receipt_path(grant).open("x", encoding="ascii") as stream:
        json.dump(receipt, stream, sort_keys=True, allow_nan=False)
    return summary


def finalize(plan, grant, instance_id, provider, action="finalize", pull=pull_snapshot, sleep=time.sleep, now=time.time):
    validate_grant(plan, grant, instance_id, action, now())
    match_instance(provider.get_instance(), grant)
    verified, stopped, destroyed = False, False, False
    try:
        if action == "stop":
            stopped = stop_owned(provider, grant, sleep)
            if stopped and receipt_path(grant).is_file():
                try:
                    mark_stopped(grant)
                    verified = True
                except (ValueError, OSError):
                    pass
        else:
            if action == "finalize":
                match_instance(provider.get_instance(), grant, prices=True)
                pull(grant)
                verify_retrieval(grant, require_stopped=False)
            else:
                current = provider.get_instance()
                match_instance(current, grant)
                if current.get("actual_status") not in ("stopped", "exited") or current.get("intended_status") != "stopped":
                    raise ValueError("Recovery destroy refuses a running instance or stale snapshot")
                verify_retrieval(grant)
            verified = True
            stopped = stop_owned(provider, grant, sleep)
            if not stopped:
                raise RuntimeError("Stop could not be verified")
            mark_stopped(grant)
            for _ in range(3):
                try:
                    provider.destroy()
                except (OSError, RuntimeError):
                    sleep(2)
                    continue
                for _ in range(3):
                    current = provider.get_instance()
                    if current is None:
                        destroyed = True
                        break
                    match_instance(current, grant)
                    sleep(2)
                if destroyed:
                    break
            if not destroyed:
                raise RuntimeError("Destroy could not be verified")
    except Exception:
        try:
            stopped = stop_owned(provider, grant, sleep)
        except Exception:
            stopped = False
        return dict(instance_id=instance_id, snapshot_verified=verified, stopped_verified=stopped,
            destroyed_verified=False, billing_closed=False,
            warning="Lifecycle failed; details withheld. Unverified data was not destroyed. Storage billing may continue; independent operator intervention required.")
    return dict(instance_id=instance_id, snapshot_verified=verified, stopped_verified=stopped,
        destroyed_verified=destroyed, billing_closed=False,
        warning="Provider state acknowledgement is not a final invoice or guaranteed spend cap. Stopped storage continues until destruction; separate volumes are not controlled.")


def source_bundle(commit, destination=None):
    if not re.fullmatch("[a-f0-9]{40}", commit):
        raise ValueError("Require the explicitly reviewed full commit hash, never HEAD or a branch")
    tree = subprocess.check_output(["git", "ls-tree", "-r", "-z", commit], cwd=ROOT, timeout=30)
    paths = []
    for entry in tree.split(b"\0"):
        if not entry:
            continue
        meta, raw = entry.split(b"\t", 1)
        name = raw.decode("utf-8")
        path = PurePosixPath(name)
        allowed = (path.parts[0] in ("src", "scripts", "tests") and path.suffix == ".py"
            or path.parts[0] == "configs" and path.suffix == ".json"
            or name in ("requirements-gpu.in", "requirements-gpu.lock", "pyproject.toml")
            or name.startswith("deploy/gpu/") and path.suffix in (".md", ".sh", ".dockerignore")
            or name == "deploy/gpu/Dockerfile")
        if not allowed or re.search(r"authorization|credential|secret|(^|[/_.-])(?:auth|grant|token|key)([/_.-]|$)", name, re.I):
            continue
        if meta.split()[0] not in (b"100644", b"100755") or ".." in path.parts:
            raise ValueError("Source bundle refuses symlinks/submodules/nonregular source")
        paths.append(name)
    if not {"requirements-gpu.lock", "scripts/train_gpu_climbing.py", "scripts/vast_pilot.py", "deploy/gpu/Dockerfile.dockerignore"} <= set(paths):
        raise ValueError("Reviewed commit does not contain the complete deployment revision")
    command = ["git", "archive", "--format=tar", commit, "--", *paths]
    if destination is None:
        return dict(approved_commit=commit, files=paths, command=command, upload_supported=False)
    destination = Path(destination).absolute()
    manifest = Path(str(destination) + ".manifest.json")
    if destination != destination.resolve() or destination.exists() or manifest.exists() or not destination.parent.is_dir():
        raise ValueError("Require new canonical archive/manifest paths under an existing parent")
    archive = subprocess.check_output(command, cwd=ROOT, timeout=30)
    hashes = {}
    with tarfile.open(fileobj=io.BytesIO(archive)) as stream:
        for member in stream:
            if member.isdir():
                if not any(name.startswith(member.name.rstrip("/") + "/") for name in paths):
                    raise ValueError("Unexpected archive directory")
                continue
            if not member.isfile() or member.name not in paths or member.name in hashes:
                raise ValueError("Unexpected archive member")
            hashes[member.name] = hashlib.sha256(stream.extractfile(member).read()).hexdigest()
    if set(hashes) != set(paths):
        raise ValueError("Archive does not contain exactly the whitelisted sources")
    with destination.open("xb") as stream:
        stream.write(archive)
    result = dict(approved_commit=commit, archive_sha256=hashlib.sha256(archive).hexdigest(), files=hashes)
    with manifest.open("x", encoding="ascii") as stream:
        json.dump(result, stream, sort_keys=True, indent=2)
        stream.write("\n")
    return result


def static_preflight():
    docker = (ROOT / "deploy/gpu/Dockerfile").read_text()
    ignore = (ROOT / "deploy/gpu/Dockerfile.dockerignore").read_text()
    if (not all(text in docker for text in ('CUDA_VISIBLE_DEVICES=""', 'JAX_PLATFORMS=cpu',
            'CMD ["--plan"]', '"/app/scripts/vast_pilot.py"', 'uv python install 3.12.13', '--require-hashes --only-binary :all:'))
            or "COPY ." in docker or "\n**\n" not in ignore
            or any("!" + name in ignore for name in ("outputs", ".git", ".venv"))
            or "**/*credential*" not in ignore or "**/*authorization*" not in ignore):
        raise ValueError("Container static safety checks failed")
    return dict(status="offline_static_only", approved=False, python="3.12.13", uv="0.11.26",
        requirements_sha256=sha(ROOT / "requirements-gpu.lock"), backend_imports_performed=False,
        docker_daemon_contacted=False, image_built=False, remote_integration_verified=False,
        immutable_base_digests=False, warning="Version tags only; OS packages are not snapshot locked. Static inspection is not a successful image build.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--plan", action="store_true")
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--preflight", action="store_true", help="Offline container/context inspection only")
    modes.add_argument("--refresh-quote", action="store_true", help="Unauthenticated public GET only; prints a proposal quote")
    modes.add_argument("--execute", action="store_true", help="Approved decommissioning only; never rent or start")
    modes.add_argument("--bundle-commit", help="Explicitly reviewed immutable commit; default only lists local archive commands")
    parser.add_argument("--write-bundle", type=Path, help="Explicit local archive creation; no upload or provider action")
    parser.add_argument("--grant", type=Path)
    parser.add_argument("--instance-id", type=int)
    parser.add_argument("--credential-file", type=Path, help="Read only after --execute grant validation")
    parser.add_argument("--action", choices=("finalize", "stop", "destroy"), default="finalize")
    args = parser.parse_args(argv)
    try:
        plan = json.loads(PLAN.read_text())
        if plan.get("schema") != "boulder_vast_pilot_plan_v1" or plan.get("status") != "proposal_only" or plan.get("approved") is not False:
            raise ValueError("The shipped plan must remain an unapproved proposal")
        if args.write_bundle and not args.bundle_commit:
            raise ValueError("--write-bundle requires an explicitly reviewed --bundle-commit")
        if args.preflight:
            if args.grant or args.credential_file or args.instance_id:
                raise ValueError("Static preflight never takes credentials or an instance")
            result = static_preflight()
        elif args.bundle_commit:
            if args.grant or args.credential_file or args.instance_id:
                raise ValueError("Local source bundling does not take provider credentials or an instance")
            result = source_bundle(args.bundle_commit, args.write_bundle)
        elif args.refresh_quote:
            if args.grant or args.credential_file or args.instance_id:
                raise ValueError("Public quote refresh never reads credentials or takes a grant")
            result = dict(status="proposal_only", approved=False, quote=refresh_quote(plan), finance_verification=plan["finance_verification"])
        elif args.execute:
            if not args.grant or not args.credential_file:
                raise ValueError("--execute requires a new paid lifecycle grant and explicit credential file")
            grant = json.loads(args.grant.read_text())
            validate_grant(plan, grant, args.instance_id, args.action)
            if args.action == "finalize":
                for key in ("stop_timer", "destroy_timer"):
                    subprocess.run(["systemctl", "--user", "is-active", "--quiet", grant["watchdog"][key]],
                        check=True, capture_output=True, timeout=10)
            provider = Provider(plan, grant, args.instance_id, args.credential_file, args.action)
            result = finalize(plan, grant, args.instance_id, provider, args.action)
        else:
            grant = None
            if args.grant:
                grant = json.loads(args.grant.read_text())
                validate_grant(plan, grant, args.instance_id, args.action)
            result = dict(status="proposal_only", approved=False, plan=plan,
                estimate=finance(plan, grant["quote"], grant["finance_verification"], grant["limits"])
                    if grant else finance(plan, plan["selected_offer"]),
                future_commands=["--refresh-quote", "--grant /run/approved-lifecycle.json --instance-id APPROVED_ID --dry-run",
                    "--grant /run/approved-lifecycle.json --instance-id APPROVED_ID --execute --action finalize --credential-file /run/vast-key"],
                warning="No credentials read or commands executed. Quotes/fees, timers, host keys and remote integration require independent verification.")
            identity = str(args.instance_id) if grant else "APPROVED_INSTANCE_ID"
            result["lifecycle_preview"] = dict(grant_validated=grant is not None, action=args.action,
                artifact_sequence="closed source -> approved SSH pull -> verified snapshot -> stop -> destroy",
                provider_requests=[dict(method="GET", url=API + "/api/v0/instances/" + identity + "/"),
                    dict(method="PUT", url=API + "/api/v0/instances/" + identity + "/", json={"state": "stopped"}),
                    dict(method="DELETE", url=API + "/api/v0/instances/" + identity + "/", condition="verified retrieval and stopped state only")])
            if args.action == "stop":
                result["lifecycle_preview"]["artifact_sequence"] = "stop and preserve data; no SSH pull or destroy"
                result["lifecycle_preview"]["provider_requests"] = result["lifecycle_preview"]["provider_requests"][:2]
            elif args.action == "destroy":
                result["lifecycle_preview"]["artifact_sequence"] = "verify bound snapshot receipt and already-stopped state -> destroy"
        print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
        return 0 if not args.execute or result["stopped_verified"] and (args.action == "stop" or result["destroyed_verified"]) else 1
    except Exception:
        # Provider bodies, subprocess errors and key paths may contain secrets.
        print("Vast pilot refused or failed; details withheld. No billing closure claimed; rental/storage may continue. Check grant/identity and use the independent stop workflow.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    if not __package__:
        sys.path.insert(0, str(ROOT))
    raise SystemExit(main())
