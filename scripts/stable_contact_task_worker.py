"""Fixed v3 facade; the dispatcher proves ownership before importing backends."""
from pathlib import Path

from scripts import contact_task_worker as shared
from scripts.contact_task_worker import load_bank

AUTH_ID = "macro2-stable-contact-support-v3"
WORKER_MODULE = "scripts.stable_contact_task_worker"


def run(c, budget, output, supervisor):
    budget.check()
    shared._request_guard(c)
    rules, job, output = supervisor.rules, budget.job, Path(output)
    from scripts.contact_task_campaign import OPERATIONS, QUOTA_CONTRACT, QUOTA_VERSION
    if (supervisor.authorization_id != AUTH_ID or supervisor.worker_module != WORKER_MODULE
            or rules.get("authorization_id") != AUTH_ID or rules.get("worker_module") != WORKER_MODULE
            or rules.get("quota_contract") != QUOTA_CONTRACT or type(rules.get("quota_version")) is not int
            or rules["quota_version"] != QUOTA_VERSION or not getattr(supervisor, "process_policy", None)):
        raise ValueError("Require exact traced stable-contact authority and frozen quota")
    if (c != job["config"] or supervisor.validate_config(c) != c
            or OPERATIONS.get(c.get("operation")) != c.get("mode")
            or job.get("authorization_sha256") != supervisor._authorization_sha256
            or output != Path(job["output"]) or output != Path(supervisor.directory) / job["id"]
            or output != output.resolve() or not output.is_dir()):
        raise ValueError("Require current stable-contact reservation/config/output")
    live = supervisor.get(job["id"])
    if any(live.get(k) != job.get(k) for k in
            ("id", "config", "output", "authorization_sha256", "fingerprint", "sources", "quota")):
        raise ValueError("Stable-contact reservation differs from authenticated live job")
    return shared.run(c, budget, output, supervisor)
