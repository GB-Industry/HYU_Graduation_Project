"""Shared Reach20 position-intent profile; the physics owner still owns grip."""

STAGED = "local_reach_staged_precision_v1"


def precision_targets(raw, xp):
    a4, a5, a6 = (raw[..., i] for i in (4, 5, 6))
    return xp.stack((xp.clip((1.+a4)/.85, 0., 1.),
        .03*xp.clip((a5-.25)/.75, 0., 1.),
        .04*xp.sign(a6)*xp.clip((xp.abs(a6)-.25)/.75, 0., 1.)), axis=-1)


def staged_descriptor():
    return dict(id=STAGED, channels=[4, 5, 6],
        target_mapping=["clip((1+a4)/.85,0,1)", ".03*clip((a5-.25)/.75,0,1)",
            ".04*sign(a6)*clip((abs(a6)-.25)/.75,0,1)"],
        slew_per_s=[.35, .015, .015], physical_motor_limits_unchanged=True,
        activation="measured_selected_source_separation")
