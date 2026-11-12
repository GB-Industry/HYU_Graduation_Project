"""Lazy worker hooks for the independent, frozen-quota goal-conditioned account.

The campaign host proves ownership and installs its integration fence before
calling run. Exceptions remain supervised failures, never converted here into
scientific results that could conceal an authority, resource or ownership halt.
"""
from pathlib import Path


def run(c, budget, output, supervisor):
    budget.check()
    from scripts.goal_conditioned_stage2_campaign import OPERATIONS, QUOTA_CONTRACT, QUOTA_VERSION

    operation = c.get("operation")
    if not isinstance(operation, str) or OPERATIONS.get(operation) != c.get("mode"):
        raise ValueError("Goal-conditioned Stage2 operation/mode mismatch")
    if (c.get("quota_contract") != QUOTA_CONTRACT or type(c.get("quota_version")) is not int
            or c["quota_version"] != QUOTA_VERSION):
        raise ValueError("Require frozen goal-conditioned quota contract/version 2")
    if operation == "select" or c.get("phase") == "test":
        raise NotImplementedError("Goal-conditioned selection/test are not implemented")
    output = Path(output)
    if operation == "legacy_probe":
        if (any(key in c for key in ("movement_goals", "movement_action")) or c.get("updates", 0) != 0
                or c.get("variant", 0) or c.get("action_scale", 1.) != 1.
                or c.get("reward_variant", "rest") != "rest"):
            raise ValueError("legacy_probe permits frozen comparisons only, without goals or optimizer updates")
        if c.get("checkpoint_job") is not None or c.get("checkpoint") is not None:
            raise NotImplementedError("Learned legacy comparisons require authorization-pinned old checkpoints; adapter pending")
        from scripts import long_stage2_worker as long
        result = long.validate(c | dict(operation="validate"), budget, output, supervisor)
        return result | dict(training_gate=False, optimizer_updates=0, stats_adaptation=False,
            legacy_probe=dict(observation_size=671, scope="frozen_zero_positive_qualification_only",
                model_variant=c.get("model_variant", "goal_relative"),
                interface="unchanged_long_stage2_671_canonicalization_and_original_physics",
                learned_policy_comparisons=dict(available=False, fabricated_zero=False,
                    requires_authorization_pinned_old_checkpoints=True,
                    status="NOT_IMPLEMENTED", evaluator="scripts.long_stage2_worker.gpu_evaluation")))
    if operation in ("import", "author", "monitor_probe"):
        # Long.run otherwise redirects any goal-bearing request to the GPU worker.
        request = {key: value for key, value in c.items() if key not in ("movement_goals", "movement_action")}
        if request.get("task_goal") in ("movement_preparation", "rest", "recovery"):
            request["task_goal"] = "redistribution"
        from scripts import long_stage2_worker as long
        return long.run(request, budget, output, supervisor)
    if not isinstance(c.get("movement_goals"), list) or not c["movement_goals"]:
        raise ValueError("New Stage2 execution requires explicit movement_goals; legacy is probe-only")
    if operation in ("validate", "train", "evaluate"):
        from scripts.movement_preparation_worker import run as movement_run
        return movement_run(c, budget, output, supervisor)
    if operation == "native":
        from scripts.movement_preparation_native import run as native_run
        return native_run(c, budget, output, supervisor)
    if operation == "export":
        from scripts.movement_preparation_policy import export
        return export(c, budget, output, supervisor)
    if operation == "video":
        from scripts.movement_preparation_video import video
        return video(c, budget, output, supervisor)
    raise NotImplementedError("Unsupported goal-conditioned Stage2 operation")
