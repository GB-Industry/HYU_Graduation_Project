"""Versioned C acceptance predicates, independent of the physics backend."""
import math
from typing import NamedTuple

from .support import MAX_SLIP_SPEED

VERSION = "c_tread_acceptance_v2"
TOUCH_SPEED_MPS = .010
REGISTRATION_M = .003
ANGLE_RAD = math.radians(2.)
FUNCTIONAL_BW = .12
STABILIZED_S = 1.


class TreadKinematics(NamedTuple):
    manifold: object
    touching: object
    invalid: object
    approach_mps: object
    tangent_mps: object
    sole_center: object
    sole_rotation: object
    normal_load_n: object


def point_speeds(xp, velocity, normal):
    vn = (velocity * normal).sum(-1)
    return xp.maximum(-vn, 0.), xp.linalg.norm(velocity-vn[...,None]*normal,axis=-1)


def pose_error(xp, center, rotation, target, frame):
    local = (center-target) @ frame
    angle = 2.*xp.arcsin(xp.clip(xp.linalg.norm(rotation-frame,axis=(-2,-1))/xp.sqrt(8.),0.,1.))
    return xp.linalg.norm(local[...,:2],axis=-1), angle


def touchdown(xp, samples, was_loaded, allowed):
    """Force-free touch cannot disarm the next loaded impact check.

    Inputs have an epoch axis first (applied, endpoint, current). A contact
    that disappears in any solve re-arms the check, including recontact within
    the same physical interval. Loaded slip is a separate owner predicate.
    """
    geometric = samples.touching | (samples.normal_load_n > 0.)
    loaded = samples.normal_load_n > 0.
    # Applied is the start-of-interval solve, endpoint is the resulting solve,
    # current may alias endpoint. Any absent or force-free predecessor rearms.
    previous = xp.concatenate((was_loaded[None],loaded[:-1]),axis=0)
    first = geometric & ~previous
    speeds = xp.where(first,samples.approach_mps,0.)
    valid_speed = (xp.isfinite(samples.approach_mps) & xp.isfinite(samples.tangent_mps) &
                   (samples.approach_mps>=0.) & (samples.tangent_mps>=0.))
    consistent = (xp.isfinite(samples.normal_load_n) & (samples.normal_load_n >= 0.) &
                  (~geometric | samples.manifold) & (~loaded | samples.touching))
    bad = (samples.invalid | ~consistent | (first & (~valid_speed | (samples.approach_mps > TOUCH_SPEED_MPS) |
                                      (samples.tangent_mps > TOUCH_SPEED_MPS)))).any(0)
    bad |= samples.manifold.any(0) & ~allowed
    return bad, samples.normal_load_n[-1] > 0., speeds.max(0)


def registered(xp, center, rotation, target, frame):
    lateral, angle = pose_error(xp, center, rotation, target, frame)
    return (lateral <= REGISTRATION_M) & (angle <= ANGLE_RAD)


def landing_checks(xp, epochs, slot, target, frame, was_loaded, allowed):
    samples = TreadKinematics(*(xp.stack(values) for values in zip(*epochs,strict=True)))
    dest = samples._replace(**{k:getattr(samples,k)[...,slot] for k in (
        "manifold","touching","invalid","approach_mps","tangent_mps","normal_load_n")})
    bad, loaded, speeds = touchdown(xp,dest,was_loaded,allowed)
    return bad, loaded, speeds, registered(xp,samples.sole_center,samples.sole_rotation,target,frame).all(0)
