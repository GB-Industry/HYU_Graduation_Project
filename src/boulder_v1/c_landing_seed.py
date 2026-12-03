"""Frozen Native C right-foot hover calibration for a detached Warp reset."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np

from .contact_geometry import canonical_geometry
from .schema import Limb
from .unified_body import Variant
from .unified_contact import ContactModel

__all__ = ["CLandingSeed", "HOVER_M", "TREAD_OFFSET_M", "prepare_c_landing"]

HOVER_M = .010
TREAD_OFFSET_M = (0., -.006, 0.)
TOE_TREAD_OFFSET_M = (0., -.018, 0.)
_DT_S = .002
_MODEL_SHA256 = "8a9e4cc655fcb7e5c69e4a4969541c989e28ac662c71a03ab935576487ba03a6"
_TRACE_SHA256 = "5324e907c38db7a3e2f954f56aaa8dc6b99fa396cd5c5367ff6e6b6c96957f00"

# Extracted without rounding from outputs/c-first-v1/landing-native/report.json
# (native_c_landing_v1 at 83a1184, MuJoCo 3.14.0). The XML digest binds both
# qpos layout and the report's motor_order; the arrays do not require the archive.
_QPOS = (
    0.005500000000000005, -0.597647056214388, 0.8969340653885806, 1.0, 0.0, 0.0, 0.0,
    -5.407537214049707e-08, -1.7222548260196125e-07, 2.1996403406172908e-08,
    1.802816806158298, 0.08352012619860462, 0.08360633859972175, 0.45022620188226253,
    0.09694827567548393, -0.6911664934546242, 1.4710586628126008, -0.08776297787716322,
    -0.11208738506916864, 0.8172671651662967, -0.14671673538391847, -0.7328925531350802,
    1.6600309525520378, 0.026436769677639343, -0.15051081397810678, 1.713356136396063,
    0.31711796124978986, -0.15279765099710454, 1.600678521344419, -0.08995341309738147,
    0.36347558489343634, 1.542974730222259, 0.22063670594427767, 0.3739603601531301,
)
_PRIOR_NM = (
    8.01655339211479, 7.875024110977435, 43.01692417143297, 1.3510448836983873,
    -8.667491739062635, -1.457074441279011, 9.59355413540213, -3.899689270033719,
    -64.54056712799883, -14.49586929422492, -7.285040345509137, -25.463395863337364,
    -5.24047995507975, -95.81563760733513, 13.263326205080938, 3.4402973814888247,
    -67.53790954506213, -29.454281285255135, 2.1098891145583694, 38.364055721918504,
    0.21290030368556534, 3.647410841272041, -1.0946541095500066, 0.3368710410716189,
    -1.1756641882243457e-08, 0.43351134154432774, 1.4374880411680866,
)
_FITTED_NM = (
    8.014154357200557, 8.392489554462868, 43.19612469460816, 1.2874269145983919,
    -9.172010740457647, -1.5297222144197777, 9.58476111432376, -4.3548367476540495,
    -64.67430035782691, -14.989283830401616, -7.429794122908492, -25.92233686074576,
    -5.903519949815348, -96.57680279163733, 13.093022597462818, 3.8576578945365183,
    -67.25078596061071, -29.009917153740076, 2.451922073816226, 38.20689225513493,
    0.573906977177684, 3.658305178770301, -1.032544765449285, 0.34597944666850294,
    0.0009803372287713447, 0.5012248314014728, 1.6244870481406317,
)

# Warp heelward diagnostic, wall_0 lane 5 LF preload, 12 mm RF tread retarget.
_TOE_QPOS = (*_QPOS[:22], 1.6587056764778085, 0.02660468256563912,
             -0.1502921782684383, 1.7117798669474191, 0.31687670530493633,
             -0.1526113050234146, 1.595781203675559, -0.09180731171645454,
             0.36303112698638446, 1.564815145420067, 0.2476946982145058, 0.37396036094364254)
_TOE_PRIOR_NM = (_PRIOR_NM[0], 8.280460193932182, *_PRIOR_NM[2:13],
                 -96.66118659128911, 12.518424466174675, 3.6371984399519173,
                 -66.72249606733493, -24.798353045620026, 5.075524249408378,
                 37.60955355379777, -0.17392695975342887, 3.726705334254777,
                 -0.2591792137183052, 0.35635313713277417, -1.4330429315423387e-08,
                 *_PRIOR_NM[25:])
_TOE_FITTED_NM = (_FITTED_NM[0], 8.595207595940241, *_FITTED_NM[2:13],
                  -96.99957728361433, 12.720571728009686, 3.9561084237680646,
                  -66.84307922174712, -26.68195303392252, 3.9347396412412303,
                  37.82964117107456, 0.3804933454581869, 3.697952425261669,
                  -0.6148073175334343, 0.35572049469908057, 0.0009803359418776281,
                  *_FITTED_NM[25:])


@dataclass(frozen=True)
class CLandingSeed:
    """Independent CPU arrays; pose in qpos order, torques in actuator order (Nm).

    Start at rest with hands detached. The Native witness requested both
    source hands on tick 0 using ``prior`` as feedforward, then blended to
    ``torque`` over 0.5 s (smoothstep) with motor impedance and RF feedback.
    The seed is not an admitted state and the fitted torque is not a control.

    ``tread_origin`` is the unshifted RF destination top surface in world
    metres. Columns of ``tread_rotation`` are lateral, along-tread and
    outward normal in world coordinates (world = origin + rotation @ local).
    The nominal sole center is at local ``(0, -.006, HOVER_M)``.
    """

    qpos: np.ndarray
    prior: np.ndarray
    torque: np.ndarray
    tread_origin: np.ndarray
    tread_rotation: np.ndarray
    native_trace: dict[str, np.ndarray] | None = None


def _load_native_trace(artifact_dir: Path | None) -> dict[str, np.ndarray]:
    if artifact_dir is None:
        # Source-checkout convenience; installed deployments can pass a directory.
        artifact_dir = (Path(__file__).resolve().parents[3] / "boulder_prototype-progressive-curriculum"
                        / "outputs/c-first-v1/landing-native")
    with np.load(artifact_dir / "landing-RF/unified-trace.npz", allow_pickle=False) as archive:
        trace = dict(archive)
    # Same array digest as probe_large_body_motion.trace_digest. Avoid a src -> scripts dependency.
    digest = hashlib.sha256()
    for key in sorted(trace):
        digest.update(key.encode() + b"\0")
        digest.update(np.ascontiguousarray(trace[key]).tobytes())
    if digest.hexdigest() != _TRACE_SHA256:
        raise ValueError("Native C landing trace does not match the frozen witness")
    return trace


def prepare_c_landing(cm: ContactModel, *, include_native_trace: bool = False,
                      artifact_dir: str | Path | None = None, for_detached_motion: bool = False) -> CLandingSeed:
    """Reuse the calibrated nominal C high-step reset without touching live state.

    Only the calibrated 2 ms directional high-step models are supported. No files
    are needed unless ``include_native_trace`` is true. The optional read-only
    artifact path is the directory containing ``landing-RF``. Trace rows give
    normalized ``ctrl``, ``intent``, and ``grip_target`` for one 2 ms interval;
    ``time``, ``qpos`` and ``qvel`` are its endpoint, not inputs to the owner.
    The tape is a Native comparator, not a Warp or perturbation qualification.
    """
    model_matches = cm.model_sha256 == _MODEL_SHA256
    if cm.shoe == "toe-v1" and for_detached_motion and not include_native_trace:
        from .unified_contact import build_contact_model
        from .toe_shoe import toe_shoe_xml

        stock = build_contact_model(cm.layout, cm.variant, cm.profile, timestep=cm.native.opt.timestep)
        model_matches = stock.model_sha256 == _MODEL_SHA256 and cm.xml == toe_shoe_xml(stock.xml)
    if (cm.variant is not Variant.DIRECTIONAL or cm.layout.name != "asymmetric_high_step"
            or not model_matches or cm.native.opt.timestep != _DT_S):
        raise ValueError("C landing requires the calibrated directional-v1 asymmetric_high_step model at 2 ms")

    dst = int(cm.destinations[tuple(Limb).index(Limb.RIGHT_FOOT)])
    if not 0 <= dst < len(cm.hold_ids) or cm.hold_ids[dst] != "right_foot_target":
        raise ValueError("C landing requires right_foot_target as the right-foot destination")
    surface = canonical_geometry(cm.layout.scene.region(cm.hold_ids[dst])).foot_surface_frame
    trace = None
    if include_native_trace:
        trace = _load_native_trace(None if artifact_dir is None else Path(artifact_dir))
    arrays = (_TOE_QPOS, _TOE_PRIOR_NM, _TOE_FITTED_NM) if cm.shoe == "toe-v1" else (_QPOS, _PRIOR_NM, _FITTED_NM)
    return CLandingSeed(*(np.array(x) for x in arrays),
                         np.array(surface.position), np.array(surface.rotation), trace)
