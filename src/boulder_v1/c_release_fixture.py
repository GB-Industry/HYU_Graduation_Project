"""CPU-only geometry and cold-start data for a Toe-v1 RF release fixture."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .c_landing_seed import CLandingSeed, HOVER_M, TOE_TREAD_OFFSET_M, prepare_c_landing
from .contact_geometry import Frame, canonical_geometry
from .schema import Limb
from .unified_contact import ContactModel, Variant, build_contact_model
from .unified_layouts import make_unified_layout


RF = 3
SOURCE_HOLD = "rf_release_source"
DESTINATION_HOLD = "rf_release_destination"


@dataclass(frozen=True)
class CReleaseFixture:
    """Compiled plant and SI geometry. ``seed.tread_*`` describe the historical hover frame."""

    cm: ContactModel
    seed: CLandingSeed
    source_frame: Frame
    destination_frame: Frame
    hover_world_m: np.ndarray
    source_goal_world_m: np.ndarray
    destination_goal_world_m: np.ndarray
    source_offset_tread_m: tuple[float, float, float]
    destination_offset_tread_m: tuple[float, float, float]


def build_c_release_fixture(*, source_offset_tread_m=(0., 0., 0.),
                            destination_offset_tread_m=(0., 0., 0.)) -> CReleaseFixture:
    """Compile a new static plant, preserving the original hover reset and prior.

    Offsets are translations in the original tread frame (right, into wall, up
    from tread), not live model changes. ``*_goal_world_m`` are nominal sole
    centers at the tread plane, not claims about support or contact forces.
    """
    base = make_unified_layout("asymmetric_high_step")
    original = build_contact_model(base, Variant.DIRECTIONAL, shoe="toe-v1")
    seed = prepare_c_landing(original, for_detached_motion=True)
    offsets = np.asarray((source_offset_tread_m, destination_offset_tread_m), dtype=float)
    if offsets.shape != (2, 3) or not np.isfinite(offsets).all() or np.abs(offsets).max() > .010:
        raise ValueError("Release fixture translations must be finite tread-frame 3-vectors within 10 mm per axis")

    limb = Limb.RIGHT_FOOT
    old = base.scene.region(base.destinations[limb])
    rot, origin = seed.tread_rotation, seed.tread_origin
    hover = origin + rot @ (np.asarray(TOE_TREAD_OFFSET_M) + (0., 0., HOVER_M))
    local_top = np.array([(0., 0., .0055), (-.113, -.068, .045)]) + offsets
    tread_size = (old.half_size, (.027, .040, .013))
    source, destination = (replace(old, id=name, half_size=size,
                                   position=tuple(origin + rot @ (top - (0., 0., size[2]))))
                           for name, top, size in zip((SOURCE_HOLD, DESTINATION_HOLD), local_top, tread_size))
    destinations = {**base.destinations, limb: destination.id}
    starts = {**base.scene.start_configuration, limb: source.id}
    # Replace the historical RF destination rather than stacking two overlapping treads.
    scene = replace(base.scene,
                    contact_regions=tuple(r for r in base.scene.contact_regions if r.id != old.id) + (source, destination),
                    start_configuration=starts, goal_regions=tuple(destinations.values()),
                    metadata={**base.scene.metadata, "layout_id": "c_release_high_step"})
    layout = replace(base, name="c_release_high_step", scene=scene, destinations=destinations)
    cm = build_contact_model(layout, Variant.DIRECTIONAL, shoe="toe-v1")
    m, ref = cm.native, original.native
    for field in ("jnt_qposadr", "jnt_dofadr", "jnt_range", "actuator_trnid", "actuator_gear", "actuator_ctrlrange"):
        if not np.array_equal(getattr(m, field), getattr(ref, field)):
            raise RuntimeError(f"Release fixture changed calibrated motor ABI: {field}")
    if (m.nq, m.nv, m.nu) != (ref.nq, ref.nv, ref.nu) or any(
            m.actuator(j).name != ref.actuator(j).name for j in range(ref.nu)):
        raise RuntimeError("Release fixture changed the calibrated state or motor order")

    src_frame, dst_frame = (canonical_geometry(r).foot_surface_frame for r in (source, destination))
    src_goal = np.asarray(src_frame.position) + rot @ np.asarray(TOE_TREAD_OFFSET_M)
    dst_goal = np.asarray(dst_frame.position)  # narrow tread centered under the sole
    return CReleaseFixture(cm, seed, src_frame, dst_frame, hover, src_goal, dst_goal,
                           tuple(offsets[0]), tuple(offsets[1]))
