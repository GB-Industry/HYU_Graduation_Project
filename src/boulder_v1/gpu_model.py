"""Host-only, once-per-model preparation. Never used in the batched hot path."""
import hashlib

import mujoco
import numpy as np

from boulder_v1.motor_cases import case_fixture
from boulder_v1.static_state import initialize_static_reference


def climbing_model(profile="baseline"):
    keys = {"baseline": "train_baseline", "longer": "known_longer_regression", "shorter": "train_compact"}
    model, data, scene, physical, seed, metadata = case_fixture(keys[profile])
    _, manager = initialize_static_reference(model, data, scene, physical, seed, scene.start_configuration)
    # Explicit freshly admitted initial state, NOT a sparse-recording restart or
    # a claimed settled equilibrium. Source warmup is actual device integration.
    mujoco.mj_forward(model, data)
    return model, data, scene, physical, dict(
        xml=metadata["mjcf_xml"], model_xml_sha256=hashlib.sha256(metadata["mjcf_xml"].encode()).hexdigest(),
        nq=model.nq, nv=model.nv, nu=model.nu, neq=model.neq, ngeom=model.ngeom,
        timestep_s=model.opt.timestep, integrator=int(model.opt.integrator), solver=int(model.opt.solver),
        cone=int(model.opt.cone), iterations=model.opt.iterations, tolerance=model.opt.tolerance,
        profile=physical.to_dict(), source_qpos=data.qpos.tolist(),
        source_eq_active=data.eq_active.tolist(), native_intervals=0,
        capture_admitted=True, settled=False, physical_qualification=False)


def collision_inventory(model):
    """Actual installed JAX collision dispatch, not a stale feature-table guess."""
    from mujoco.mjx._src import collision_driver
    from boulder_v1.geometry_preflight import _inspector
    pairs = {}
    _inspector(model, 0., 1e-6, .001, pair_records=pairs)
    unsupported = []
    for a, b in pairs:
        kinds = tuple(sorted((int(model.geom_type[a]), int(model.geom_type[b]))))
        if kinds not in collision_driver._COLLISION_FUNC:
            unsupported.append(dict(geoms=[model.geom(a).name, model.geom(b).name], types=list(kinds)))
    return dict(eligible_pairs=len(pairs), jax_unsupported_pairs=unsupported,
        actuator_dyntype=np.unique(model.actuator_dyntype).tolist(),
        equality_types=model.eq_type.tolist(), nsensor=model.nsensor)
