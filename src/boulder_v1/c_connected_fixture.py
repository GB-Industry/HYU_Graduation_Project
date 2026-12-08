"""Backed wall fixtures for connected C transfer; geometry never changes live."""
from dataclasses import replace

import numpy as np

from .c_release_fixture import DESTINATION_HOLD, build_c_release_fixture
from .contact_geometry import canonical_geometry
from .schema import WallSurface
from .unified_contact import build_contact_model


def build_connected_fixture(*, recess_mm=45., destination_tread_mm=(20., -8., -15.)):
    delta = np.asarray(destination_tread_mm, dtype=float)
    if not 25. <= recess_mm <= 55. or delta.shape != (3,) or not np.isfinite(delta).all() or np.abs(delta).max() > 30.:
        raise ValueError("Invalid backed wall or destination offset")
    fixture = build_c_release_fixture()
    cm = fixture.cm
    layout, scene = cm.layout, cm.layout.scene
    wall, = scene.walls
    face = recess_mm/1000.
    wall = replace(wall, center=(wall.center[0], face+wall.size[1], wall.center[2]))
    regions, backs = [], []
    for region in scene.contact_regions:
        pos = np.asarray(region.position)
        rot = np.asarray(canonical_geometry(region).body_frame.rotation)
        size = region.half_size
        if region.id == DESTINATION_HOLD:
            pos = pos + rot @ (delta/1000.)
        regions.append(replace(region, position=tuple(pos)))
        start = pos if size is None else pos + rot @ (0., .60*size[1], -.60*size[2])
        hx,hz = (.45*region.radius,)*2 if size is None else (.65*size[0],.30*size[2])
        end = face+.008
        if start[1]<end:
            backs.append(WallSurface(f"back_{region.id}", (start[0], (start[1]+end)/2., start[2]),
                                     (hx,(end-start[1])/2.,hz), friction=wall.friction))
    name="c_connected_high_step"
    layout=replace(layout,name=name,scene=replace(scene,walls=(wall,*backs),contact_regions=tuple(regions),
                   metadata={**scene.metadata,"layout_id":name}))
    model=build_contact_model(layout,cm.variant,cm.profile,shoe=cm.shoe)
    for field in ("jnt_qposadr","jnt_dofadr","jnt_range","actuator_trnid","actuator_gear","actuator_ctrlrange"):
        np.testing.assert_array_equal(getattr(model.native,field),getattr(cm.native,field))
    dst=canonical_geometry(layout.scene.region(DESTINATION_HOLD)).foot_surface_frame
    return replace(fixture,cm=model,destination_frame=dst,destination_goal_world_m=np.asarray(dst.position),
                   destination_offset_tread_m=tuple(delta/1000.))
