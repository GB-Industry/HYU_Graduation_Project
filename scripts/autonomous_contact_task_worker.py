"""Fixed new-authority facade over the shared H8/636 contact-task worker.

No account construction, identity substitution or caller-selected module paths.
The host still owns worker proof, STOP handling and the Native integration fence.
"""
from pathlib import Path

from scripts import contact_task_worker as shared
from scripts.contact_task_worker import load_bank

AUTH_ID = "macro2-autonomous-task-support-v2"
WORKER_MODULE = "scripts.autonomous_contact_task_worker"


def run(c, budget, output, supervisor):
    budget.check()
    shared._request_guard(c)
    from scripts.contact_task_campaign import OPERATIONS, QUOTA_CONTRACT, QUOTA_VERSION

    rules = getattr(supervisor, "rules", None)
    job = budget.job
    output = Path(output)
    if (getattr(supervisor, "authorization_id", None) != AUTH_ID
            or getattr(supervisor, "worker_module", None) != WORKER_MODULE
            or not isinstance(rules, dict) or rules.get("authorization_id") != AUTH_ID
            or rules.get("worker_module") != WORKER_MODULE
            or rules.get("quota_contract") != QUOTA_CONTRACT or type(rules.get("quota_version")) is not int
            or rules["quota_version"] != QUOTA_VERSION):
        raise ValueError("Require the explicit autonomous contact-task authority/module/frozen quota")
    if (c != job["config"] or supervisor.validate_config(c) != c
            or OPERATIONS.get(c.get("operation")) != c.get("mode")
            or c.get("quota_contract") != QUOTA_CONTRACT or type(c.get("quota_version")) is not int
            or c["quota_version"] != QUOTA_VERSION
            or not isinstance(job.get("authorization_sha256"), str)
            or job["authorization_sha256"] != supervisor._authorization_sha256
            or output != Path(job["output"]) or output != Path(supervisor.directory)/job["id"]
            or output != output.resolve() or not output.is_dir()):
        raise ValueError("Require current autonomous job/auth/config/canonical output")
    live = supervisor.get(job["id"])
    if any(live.get(key) != job.get(key) for key in
            ("id", "config", "output", "authorization_sha256", "fingerprint", "sources", "quota")):
        raise ValueError("Autonomous current job differs from its authenticated reservation")
    # Pass the real supervisor unchanged; downstream old-only guards stay closed.
    return shared.run(c, budget, output, supervisor)
