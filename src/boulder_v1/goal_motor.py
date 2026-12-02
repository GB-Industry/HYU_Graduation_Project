"""Measured-state differential IK for bounded motor commands, not contact admission."""
from dataclasses import dataclass

import mujoco
import numpy as np

from .runtime import IMPEDANCE_GAINS


@dataclass(frozen=True)
class FrameGoal:
    body: int
    point: np.ndarray
    goal: np.ndarray
    rotation: np.ndarray | None = None
    goal_rotation: np.ndarray | None = None
    weight: float = 1.
    angular_weight: float = .12


class GoalMotor:
    """Full-ROM reference updates; virtual root columns never produce controls.

    Goals use current world points and desired world frames. Retained contact
    frames can be weighted alongside the moving limb and pelvis. The physical
    owner must still verify loads, slip, collision, ROM and grip on each tick.
    """

    def __init__(self, model):
        if (not np.all(model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT)
                or not np.all(model.actuator_ctrllimited) or not np.all(model.actuator_gear[:,0] > 0)):
            raise ValueError("Expected bounded scalar joint actuators")
        joints = model.actuator_trnid[:,0]
        if (len(set(joints)) != model.nu or not np.all(model.jnt_type[joints] == mujoco.mjtJoint.mjJNT_HINGE)
                or not np.all(model.jnt_limited[joints])):
            raise ValueError("Expected distinct ROM-limited hinge motors")
        self.model = model
        self.qa, self.va = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
        self.limits = model.jnt_range[joints]
        self.gear = model.actuator_gear[:,0]
        kinds = [model.joint(int(i)).name.removeprefix("left_").removeprefix("right_").split("_")[0] for i in joints]
        self.kp, self.kd = np.asarray([IMPEDANCE_GAINS.get(k,(18.,1.5)) for k in kinds]).T
        self.jp = np.empty((3,model.nv))
        self.jr = np.empty_like(self.jp)

    def target(self, data, prior, goals, *, motors=None, virtual_root=False, posture_weight=.10):
        """Return a new joint target around the measured pose, not a reset-centered box."""
        m = self.model
        take = np.arange(m.nu) if motors is None else np.flatnonzero(motors)
        if not len(take) or not goals or len(prior) != m.nu or not 0. <= posture_weight <= 1.:
            raise ValueError("Expected active motors, goal frames and bounded posture weighting")
        root = np.flatnonzero(m.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
        if virtual_root and len(root) != 1:
            raise ValueError("Virtual root requires exactly one free joint")
        nroot = 6 if virtual_root else 0
        cols = np.r_[np.arange(m.jnt_dofadr[root[0]],m.jnt_dofadr[root[0]]+6),self.va[take]] if virtual_root else self.va[take]
        current = data.qpos[self.qa]
        rows, rhs = [], []
        for g in goals:
            if not 0. < g.weight <= 20. or not 0. <= g.angular_weight <= 1.:
                raise ValueError("Invalid goal weights")
            mujoco.mj_jac(m,data,self.jp,self.jr,g.point,g.body)
            rows.append(g.weight*self.jp[:,cols])
            rhs.append(g.weight*np.clip(g.goal-g.point,-.08,.08))
            if g.rotation is not None and g.goal_rotation is not None and g.angular_weight:
                quat, delta = np.empty(4),np.empty(3)
                mujoco.mju_mat2Quat(quat,np.ascontiguousarray(g.goal_rotation @ g.rotation.T).ravel())
                mujoco.mju_quat2Vel(delta,quat if quat[0]>=0 else -quat,1.)
                rows.append(g.weight*g.angular_weight*self.jr[:,cols])
                rhs.append(g.weight*g.angular_weight*np.clip(delta,-.30,.30))
        j, err = np.concatenate(rows),np.concatenate(rhs)
        if not (np.isfinite(j).all() and np.isfinite(err).all() and np.isfinite(prior).all()):
            raise ValueError("Nonfinite motion reference")
        # Keep posture bias in the damped task nullspace. Re-solve once when
        # the requested step clips at ROM, so remaining joints can contribute.
        wish = np.r_[np.zeros(nroot),posture_weight*(prior[take]-current[take])]
        lo = np.r_[np.full(nroot,-.035),np.maximum(-.09,self.limits[take,0]-current[take])]
        hi = np.r_[np.full(nroot,.035),np.minimum(.09,self.limits[take,1]-current[take])]
        free = np.ones(cols.size,bool)
        step = np.zeros(cols.size)
        for _ in range(2):
            jf = j[:,free]
            if not free.any():
                break
            correction = err - j[:,~free]@step[~free] - jf@wish[free]
            step[free] = wish[free] + jf.T @ np.linalg.solve(jf@jf.T+1e-5*np.eye(len(err)),correction)
            saturated = free & ((step<lo)|(step>hi))
            step = np.clip(step,lo,hi)
            if not saturated.any():
                break
            free &= ~saturated
        wanted = np.asarray(prior,dtype=float).copy()
        wanted[take] = current[take]+step[nroot:]
        return np.clip(wanted,*self.limits.T)

    def command(self, data, reference, rate, wanted, feedforward, *, stiffness=1.):
        """Use the existing 0.5 rad/s, 2 rad/s^2 discrete reference brake."""
        dt = self.model.opt.timestep
        accel = 2.*dt

        def brake(distance):
            distance = np.maximum(0.,distance)
            n = np.maximum(1.,np.ceil((np.sqrt(1.+8.*distance/(accel*dt))-1.)/2.))
            return (distance/dt+accel*n*(n-1.)/2.)/n

        lo = np.maximum(np.maximum(-.5,rate-accel),-brake(reference-self.limits[:,0]))
        hi = np.minimum(np.minimum(.5,rate+accel),brake(self.limits[:,1]-reference))
        if (np.any(lo>hi+2e-6) or np.any(np.asarray(stiffness)<=0.) or
                not all(np.isfinite(x).all() for x in (reference,rate,wanted,feedforward,stiffness))):
            raise ValueError("Invalid bounded motor reference")
        rate = np.clip(.5*np.clip(8.*(wanted-reference),-1.,1.),np.minimum(lo,hi),hi)
        reference = reference+dt*rate
        tau = feedforward+stiffness*self.kp*(reference-data.qpos[self.qa])-np.sqrt(stiffness)*self.kd*data.qvel[self.va]
        return reference,rate,np.clip(tau/self.gear,*self.model.actuator_ctrlrange.T)
