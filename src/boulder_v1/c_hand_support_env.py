"""Experimental three-support hand servo with coupled hinge objectives."""
from __future__ import annotations

import jax
import jax.numpy as jp
import numpy as np

from .c_goal_env import CGoalEnv, LOAD, PELVIS, ROTATION, WAYPOINT, _blend, _row_solve
from .gpu_support import point_jacobians


class CHandSupportEnv(CGoalEnv):
    """Detached LH only. A quiet support command leaves the old servo intact."""

    def __init__(self, cm, nworld, *, fixture, eval_bank="train", seed=0):
        if fixture["layout"] != "slab_hand":
            raise ValueError("Hand-support experiment requires the admitted Toe-v1 slab hand fixture")
        super().__init__(cm, nworld, fixture=fixture, family="detached_hand", eval_bank=eval_bank, seed=seed)
        self.initial_case_indices = (jp.arange(nworld, dtype=jp.int32)+seed % len(self.table[0])) % len(self.table[0])
        self.pelvis_span = jp.asarray([.035, .022, .028])
        self.rotation_span = jp.asarray([.10, .10, .12])
        self.waypoint_span = jp.asarray([.034, .024, .028])
        self.support_task_frame = jp.asarray([1.25, 2.5, 2.5, 2.5, 1.25])
        self.contracts["observation"]["id"] = "c_slab_coupled_hand_obs_v1"
        self.contracts["action"].update(id="c_slab_coupled_hand_action_v1",
            pelvis_span_m=np.asarray(self.pelvis_span).tolist(), pelvis_rotation_span_rad=np.asarray(self.rotation_span).tolist(),
            waypoint_span_m=np.asarray(self.waypoint_span).tolist(), load_bias="bounded_rf_share_to_pelvis_lateral_objective")
        self.contracts["environment"].update(goal="hand_support", controller="three_contact_coupled_measured_ik_v1")
        self.curriculum_report["cases"] = [dict(row, family="hand_support") for row in self.curriculum_report["cases"]]

    def _start(self, s, epoch, keys, sample=None, ref=None, rate=None, weights=None):
        if sample is None and self._initial is None:
            sample = self.initial_case_indices
        return super()._start(s, epoch, keys, sample, ref, rate, weights)

    def _target(self, d, g, action, normal_load):
        points = self._points(d)
        wanted_palm = g.source_points[:,0]+_blend(g.progress)[:,None]*(g.target-g.source_points[:,0])
        wanted_palm += action[:,WAYPOINT]*self.waypoint_span
        prior = self._hand_target(d, wanted_palm)
        pelvic = action[:,PELVIS]*self.pelvis_span
        rot = action[:,ROTATION]*self.rotation_span
        bias = action[:,LOAD]
        share = lambda load: load[:,1]/jp.maximum(load.sum(1), 1.)
        error = share(g.load)-.12*bias-share(normal_load)
        lateral = jp.clip(.14*error, -.018, .018)*jp.abs(bias)
        # Positive load bias unloads RF. Measured feedback corrects the lateral
        # target, rather than applying a commanded wrench to the body.
        pelvic = pelvic.at[:,0].add(lateral)
        # Leave most of the calibrated retained-joint servo in charge.
        moving = jp.maximum(jp.abs(action[:,PELVIS]).max(1),
                    jp.maximum(jp.abs(action[:,ROTATION]).max(1), jp.abs(bias)))

        def coupled():
            root = d.xpos[:,self.root_body]
            point = jp.concatenate((points, root[:,None]), 1)
            target = jp.concatenate((g.source_points.at[:,0].set(wanted_palm), (g.root+pelvic)[:,None]), 1)
            jac = point_jacobians(self.ancestors, d.cdof, point,
                                  d.subtree_com[:,self.root_body,None])[...,self.cols]
            weight = self.support_task_frame
            jac = (weight[None,:,None,None]*jac).reshape(self.n,15,33)
            pos_err = (.85*jp.clip(target-point,-.055,.055)*weight[None,:,None]).reshape(self.n,15)
            root_j = jp.broadcast_to(jp.eye(3,33,k=3)*.12, (self.n,3,33))
            rotation_err = .5*jp.cross(d.xmat[:,self.root_body],g.root_frame,axis=1).sum(2)+rot
            joint = d.qpos[:,self.qadr]
            delta = _row_solve(jp.concatenate((jac,root_j),1), jp.concatenate((pos_err,.12*rotation_err),1),
                               jp.pad(.12*(prior-joint),((0,0),(6,0))),.002)[:,6:]
            amount = (.24*_blend(jp.clip(2.5*moving,0.,1.)))[:,None]
            return prior + amount*(joint+jp.clip(delta,-.075,.075)-prior)
        wanted = jax.lax.cond((moving>0.).any(),coupled,lambda:prior)
        return jp.clip(wanted+action[:,:27]*self.span,self.ranges[:,0],self.ranges[:,1])
