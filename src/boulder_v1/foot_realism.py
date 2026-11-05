"""Read-only contact-style/load-sharing features; no controller or physics owner.

Shoe yaw, sole tilt and anatomical load location are distinct quantities. A box
manifold corner on an edge does not by itself establish deliberate edging.
All force vectors are world forces ON the climber, never unsigned support loads.
"""
import numpy as np


def shoe_orientation(rotation,surface_normal=(0.,0.,1.),wall_into=(0.,1.,0.),*,xp=np):
    r=xp.asarray(rotation); n=xp.asarray(surface_normal); into=xp.asarray(wall_into)
    n=n/xp.maximum(xp.linalg.norm(n,axis=-1,keepdims=True),1e-12)
    toe=r[..., :,1]; sole=r[..., :,2]
    forward=into-n*xp.sum(into*n,axis=-1,keepdims=True)
    tangent=toe-n*xp.sum(toe*n,axis=-1,keepdims=True)
    available=(xp.linalg.norm(forward,axis=-1)>1e-8)&(xp.linalg.norm(tangent,axis=-1)>1e-8)
    yaw=xp.arctan2(xp.sum(n*xp.cross(forward,tangent),axis=-1),xp.sum(forward*tangent,axis=-1))
    tilt=xp.arccos(xp.clip(xp.sum(sole*n,axis=-1),-1.,1.))
    return xp.where(available,yaw*180./xp.pi,0.),tilt*180./xp.pi,available


def contact_style(points,normal_forces,center,rotation,half_size,*,left=True,eligible=None,xp=np):
    """Force-weighted sole locations, not invented region-specific collision laws.

    Anatomical medial is local +X on left, -X on right; +Y is the toe. Bands are
    the outer 20% of each sole dimension. Corner bands intentionally overlap.
    """
    points=xp.asarray(points); force=xp.maximum(xp.asarray(normal_forces),0.)
    local=xp.einsum("...ji,...cj->...ci",xp.asarray(rotation),points-xp.asarray(center)[...,None,:])
    normalized=local/xp.asarray(half_size)[...,None,:]
    # Sidewalls are not sole-edge support. Caller eligibility may additionally
    # require real surface/friction/normal admission; this helper cannot certify it.
    force=force*(normalized[...,2]<=-.8)
    if eligible is not None:force=force*xp.asarray(eligible)
    total=xp.sum(force,axis=-1); denominator=xp.maximum(total,1e-12)
    cop=xp.sum(normalized*force[...,None],axis=-2)/denominator[...,None]
    medial_sign=1. if left else -1.
    medial=xp.sum(force*(normalized[...,0]*medial_sign>=.6),axis=-1)/denominator
    lateral=xp.sum(force*(normalized[...,0]*medial_sign<=-.6),axis=-1)/denominator
    toe=xp.sum(force*(normalized[...,1]>=.6),axis=-1)/denominator
    heel=xp.sum(force*(normalized[...,1]<=-.6),axis=-1)/denominator
    # A balanced four-corner patch is not classified as inside/outside edging.
    dominant_medial=(medial>=.7)&(cop[...,0]*medial_sign>=.5)&(total>5.)
    dominant_lateral=(lateral>=.7)&(cop[...,0]*medial_sign<=-.5)&(total>5.)
    return dict(local_points_m=local,normalized_points=normalized,cop_normalized=cop,
        normal_force_N=total,toe_fraction=toe,heel_fraction=heel,medial_fraction=medial,lateral_fraction=lateral,
        dominant_medial=dominant_medial,dominant_lateral=dominant_lateral,measurement_available=total>0.)


def signed_load_sharing(foot_world,hand_world,bodyweight_N,*,xp=np):
    feet=xp.asarray(foot_world); hands=xp.asarray(hand_world)
    fz=xp.sum(feet[...,2],axis=-1); hz=xp.sum(hands[...,2],axis=-1)
    return dict(feet_vertical_N=fz,hands_vertical_N=hz,feet_weight_fraction=fz/bodyweight_N,
        hands_weight_fraction=hz/bodyweight_N,net_hand_external_force_norm_sum_N=xp.sum(xp.linalg.norm(hands,axis=-1),axis=-1))


def normalized_effort(torque,limits,*,xp=np):
    """Squared capacity-normalized motor torque; explicitly a static effort proxy."""
    return xp.sum(xp.square(xp.asarray(torque)/xp.maximum(xp.asarray(limits),1e-12)),axis=-1)


def shoe_plane_clearance(center,rotation,half_size,surface_point,normal,*,xp=np):
    """Whole rigid-box clearance to a unit-normal support plane, not hold SAT gap."""
    n=xp.asarray(normal);r=xp.asarray(rotation)
    distance=xp.sum((xp.asarray(center)-xp.asarray(surface_point))*n,axis=-1)
    radius=xp.sum(xp.abs(xp.einsum("...i,...ij->...j",n,r))*xp.asarray(half_size),axis=-1)
    return distance-radius


def foot_only_support_margin(points,projection):
    """Horizontal contact-hull distance. Hands/moments make this noncertifying."""
    points=sorted(set(map(tuple,np.asarray(points)[:,:2])))
    p=np.asarray(projection)[:2]
    if not points:return None
    def cross(a,b,c):return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    lower=[];upper=[]
    for target,sequence in ((lower,points),(upper,list(reversed(points)))):
        for point in sequence:
            while len(target)>=2 and cross(target[-2],target[-1],point)<=0:target.pop()
            target.append(point)
    hull=lower[:-1]+upper[:-1] if len(points)>1 else points
    distance=[]
    for i,a in enumerate(hull):
        a=np.asarray(a);b=np.asarray(hull[(i+1)%len(hull)]);edge=b-a
        t=np.clip(np.dot(p-a,edge)/max(float(edge@edge),1e-20),0.,1.)
        distance.append(float(np.linalg.norm(p-a-t*edge)))
    inside=len(hull)>=3 and all(cross(hull[i],hull[(i+1)%len(hull)],p)>=-1e-12 for i in range(len(hull)))
    return min(distance)*(1. if inside else -1.)
