"""Device measured-posture support math. Planned forces never enter physics.

The bounded allocator follows Native's affine/L1-foot/hand-ball/motor-slab
Dykstra projection, in float64 SOLVER arithmetic. Physics and actor data remain
float32. An unresolved estimate is a controller failure, not fake support.
"""
import jax
import jax.numpy as jp
from jax.experimental import enable_x64


def point_jacobians(ancestors,cdof,points,root_com):
    """World point Jacobians from the same COM-centered CDOF as Native."""
    linear=cdof[...,None,:,3:]+jp.cross(cdof[...,None,:,:3],points[..., :,None,:]-root_com[..., :,None,:])
    return jp.swapaxes(linear*ancestors[..., :, :,None],-1,-2)


def allocate(root,bias,nominal,foot_rotation,friction,hand_capacity,motor_rows,motor_bias,motor_limits,active,enabled=True,*,max_iterations=2000):
    """One fixed 12-coordinate estimate: LF/RF/LH/RH, disabled blocks exactly zero."""
    with enable_x64():
        root,bias,nominal,foot_rotation,friction,hand_capacity,motor_rows,motor_bias,motor_limits=(
            jp.asarray(v,jp.float64) for v in (root,bias,nominal,foot_rotation,friction,hand_capacity,motor_rows,motor_bias,motor_limits))
        active=jp.asarray(active,bool);mask=jp.repeat(active,3)
        root=root*mask;motor_rows=motor_rows*mask;nominal=nominal*mask
        # Root balance has six rows; a Moore-Penrose solve also detects rank loss
        # through its explicit residual. No regularized root wrench is injected.
        pinv=jp.linalg.pinv(root,rtol=1e-12)
        force=nominal+pinv@(bias-root@nominal)

        def assess(f):
            torque=motor_bias-motor_rows@f
            local=jp.einsum("fji,fj->fi",foot_rotation,f.reshape(4,3)[:2])
            feet=(local[:,2]>5.)&(jp.sum(jp.abs(local[:,:2]),axis=-1)<=friction*local[:,2]+1e-8)
            hands=jp.linalg.norm(f.reshape(4,3)[2:],axis=-1)<=hand_capacity
            finite=jp.all(jp.isfinite(f))&jp.all(jp.isfinite(torque))
            residual=jp.max(jp.abs(root@f-bias))
            valid=finite&(residual<=1e-8)&jp.all(jp.abs(torque)<=motor_limits)
            valid &= jp.all(feet|~active[:2])&jp.all(hands|~active[2:])&jp.all(jp.where(mask,0.,f)==0.)
            return valid,torque,residual

        def project(f,k):
            def affine(_):return f+pinv@(bias-root@f)
            def foot(_):
                index=(k-1)//5;side=(k-1)%5
                signs=jp.array([[0.,0.,-1.],[1.,1.,0.],[1.,-1.,0.],[-1.,1.,0.],[-1.,-1.,0.]],jp.float64)
                local=signs[side].at[2].set(jp.where(side==0,-1.,-friction[index]))
                normal=jp.zeros(12,jp.float64).at[jp.arange(3)+3*index].set(foot_rotation[index]@local)
                bound=jp.where(side==0,-5.-1e-9,-1e-9)
                result=f-jp.maximum(0.,normal@f-bound)/jp.maximum(normal@normal,1e-30)*normal
                return jp.where(active[index],result,f)
            def hand(_):
                index=k-11;block=jp.arange(3)+3*(index+2);vector=f[block]
                radius=jp.maximum(0.,hand_capacity[index]-jp.minimum(1e-9,hand_capacity[index]/2.))
                projected=vector*jp.minimum(1.,radius/jp.maximum(jp.linalg.norm(vector),1e-30))
                return f.at[block].set(projected)
            def disabled(_):
                index=k-13;block=jp.arange(3)+3*index
                return f.at[block].set(jp.where(active[index],f[block],0.))
            def motor(_):
                index=k-17;row=motor_rows[index];value=row@f;norm=row@row
                buffer=jp.minimum(1e-9,motor_limits[index]/2.)
                desired=jp.clip(value,motor_bias[index]-motor_limits[index]+buffer,motor_bias[index]+motor_limits[index]-buffer)
                return f+jp.where(norm>0,(desired-value)/jp.maximum(norm,1e-30),0.)*row
            category=jp.where(k==0,0,jp.where(k<11,1,jp.where(k<13,2,jp.where(k<17,3,4))))
            return jax.lax.switch(category,(affine,foot,hand,disabled,motor),operand=None)

        valid,_,_=assess(force);valid=jp.where(enabled,valid,True);count=17+motor_rows.shape[0]
        corrections=jp.zeros((count,12),jp.float64)
        def condition(carry):return (carry[0]<max_iterations)&~carry[3]
        def iteration(carry):
            index,f,corrections,_=carry;previous=f
            def one(k,c):
                f,corrections,change=c;trial=f+corrections[k];candidate=project(trial,k);correction=trial-candidate
                change=jp.maximum(change,jp.max(jp.abs(correction-corrections[k])))
                return candidate,corrections.at[k].set(correction),change
            f,corrections,change=jax.lax.fori_loop(0,count,one,(f,corrections,jp.asarray(0.,jp.float64)))
            admitted,_,_=assess(f)
            done=admitted&(change<=1e-10)&(jp.max(jp.abs(f-previous))<=1e-10)
            return index+1,f,corrections,done
        iterations,force,_,_=jax.lax.while_loop(condition,iteration,(jp.asarray(0,jp.int32),force,corrections,valid))
        valid,torque,residual=assess(force)
        return jp.where(enabled,torque,0.).astype(jp.float32),jp.where(enabled,valid,True),jp.where(enabled,force,0.).astype(jp.float32),residual,iterations
