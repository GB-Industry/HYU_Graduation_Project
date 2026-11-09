"""Matched front/side display-only exports in one existing supervised job.

No CLI, rollout, policy loading or result.json writes. The supervisor seals the
returned report and all artifacts directly under the canonical job output.
"""
from scripts import stage1_video as base


def run(c, budget, output, supervisor) -> dict:
    report = None
    for view in ("front", "side"):
        result = base.run(c, budget, output, supervisor, horizon_s=10., view=view,
                          artifact_prefix=view + "-")
        if report is None:
            report = {key: value for key, value in result.items() if key not in (
                "camera", "panels", "frame_cursor_s", "artifacts", "commands", "display_changes",
                "view", "artifact_prefix", "hidden_geoms")}
            report.update(views={}, artifacts={}, commands=[], display_changes=[], variant=c.get("variant"))
        report["views"][view] = result
        report["commands"].extend(result["commands"])
        report["display_changes"].extend(result["display_changes"])
        report["input_sha256"].update(result["input_sha256"])
        if not result["complete"]:
            report.update(complete=False, artifacts={}, stop_reason=result.get("stop_reason", "Incomplete " + view))
            break
        report["artifacts"].update(result["artifacts"])
    return report
