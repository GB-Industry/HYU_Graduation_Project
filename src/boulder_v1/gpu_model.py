"""Host-only, once-per-model preparation. Never used in the batched hot path."""
import hashlib

import mujoco
import numpy as np

from boulder_v1.motor_cases import case_fixture, case_profile
from boulder_v1.static_state import initialize_static_reference

REST_FIXTURES = ("symmetric", "asymmetric", "symmetric_slope15", "symmetric_slope25",
                 "asymmetric_slope15", "asymmetric_slope25")


def climbing_model(profile="baseline", *, fixture=None, source_qpos=None, factory=None):
    """Capture a fresh source; resting overrides are coordinates, never checkpoints.

    None/high_reach retain the original case construction and admission path.
    Resting construction is supplied by natural_stance, with no implicit source
    compression, retargeting, integration, or adoption of a settled reference.
    """
    if fixture is not None and (type(fixture) is not str or fixture not in ("high_reach", *REST_FIXTURES)):
        raise ValueError("Unknown climbing fixture")
    if factory is not None and (not callable(factory) or profile != "baseline" or fixture != "symmetric_slope15"):
        raise ValueError("Custom factory requires the baseline symmetric_slope15 fixture")
    if source_qpos is not None:
        values = np.asarray(source_qpos)
        if (fixture not in REST_FIXTURES or values.shape != (32,)
                or values.dtype.kind not in "fi" or not np.isfinite(values).all()):
            raise ValueError("source_qpos requires a finite real [32] resting source")
        source_qpos = values.astype(float, copy=True)
    keys = {"baseline": "train_baseline", "longer": "known_longer_regression", "shorter": "train_compact"}
    if fixture in REST_FIXTURES:
        if factory is None:
            from boulder_v1.natural_stance import make_fixture
            model, data, scene, physical, seed, metadata = make_fixture(
                fixture, profile=None if profile == "baseline" else case_profile(keys[profile]))
        else:
            model, data, scene, physical, seed, metadata = factory(profile=None)
        if source_qpos is not None:
            seed = source_qpos
    else:
        model, data, scene, physical, seed, metadata = case_fixture(keys[profile])
    _, manager = initialize_static_reference(model, data, scene, physical, seed, scene.start_configuration)
    # Explicit freshly admitted initial state, NOT a sparse-recording restart or
    # a claimed settled equilibrium. Source warmup is actual device integration.
    mujoco.mj_forward(model, data)
    identity = dict(
        xml=metadata["mjcf_xml"], model_xml_sha256=hashlib.sha256(metadata["mjcf_xml"].encode()).hexdigest(),
        nq=model.nq, nv=model.nv, nu=model.nu, neq=model.neq, ngeom=model.ngeom,
        timestep_s=model.opt.timestep, integrator=int(model.opt.integrator), solver=int(model.opt.solver),
        cone=int(model.opt.cone), iterations=model.opt.iterations, tolerance=model.opt.tolerance,
        profile=physical.to_dict(), source_qpos=data.qpos.tolist(),
        source_eq_active=data.eq_active.tolist(), native_intervals=0,
        capture_admitted=True, settled=False, physical_qualification=False)
    if fixture in REST_FIXTURES:
        identity["fixture"] = fixture
    return model, data, scene, physical, identity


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
