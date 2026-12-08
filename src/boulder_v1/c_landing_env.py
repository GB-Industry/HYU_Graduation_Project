"""Goal-relative C right-shoe descent, using the common Warp contact owner."""
from __future__ import annotations

import hashlib

import jax
import jax.numpy as jp
import numpy as np

from .c_landing_seed import HOVER_M, TOE_TREAD_OFFSET_M, TREAD_OFFSET_M, prepare_c_landing
from .contact_geometry import canonical_geometry
from .gpu_env import motor_reference
from .gpu_fast_rollout import _mask_integration_fields
from .gpu_support import point_jacobians
from .stance_coordination import coordination_matrix
from .unified_gpu import WarpContactEnv
from .unified_learning_env import Episode, UnifiedLearningEnv, _lanes
from .whole_body_env import WholeBodyEnv, residual_ranges

RF, LF = 3, 2
LOAD_N, GUARD_SPEED, DURATION = 15., .010, 6.
PRESS_DEPTH_M, PRESS_CAP_N = .0025, 20.


def sole_orientation_error(sole, target):
    """Small-angle world-frame residual from matching frame columns."""
    return .5 * jp.cross(sole, target[None], axis=1).sum(2)


class CLandingEnv:
    """Landing-only, with a motor feedback prior and 30 policy residual channels.

    The right-knee policy coordinate sets descent speed: neutral hovers,
    positive approaches, negative raises. All 27 coordinates also retain a
    bounded hinge trim (smaller on the landing leg). Grip intent is explicit.
    """

    action_size = active_actions = 30
    metric_names = ("longest_task_window_s", "first_touch", "first_touch_normal_mps", "first_touch_tangent_mps",
                    "destination_admitted", "terminal_destination_normal_n", "peak_destination_normal_n",
                    "peak_foot_slip_mps", "peak_destination_loaded_slip_mps", "absolute_work_j", "peak_limb_m",
                    "peak_root_m", "peak_com_m", "max_shoe_alignment_rad", "fatigue_loss", "allocation_used")
    _allocate = UnifiedLearningEnv._allocate
    _reset_done = UnifiedLearningEnv._reset_done
    step = UnifiedLearningEnv.step
    _calm = WholeBodyEnv._calm

    def __init__(self, cm, nworld, *, task="landing", side="right", controller="residual", schedule="standard",
                 exploration="independent", reset_bank="nominal", _detached_motion=False, _release_fixture=None):
        if (task, side, controller, schedule, exploration, reset_bank) != (
                "landing", "right", "residual", "standard", "independent", "nominal"):
            raise ValueError("Landing v1 requires nominal right-foot reset and standard independent residual control")
        if _release_fixture is None:
            self.seed = prepare_c_landing(cm, for_detached_motion=_detached_motion)
        else:
            if (_release_fixture.cm is not cm or cm.layout.name not in ("c_release_high_step", "c_connected_high_step")
                    or cm.shoe != "toe-v1"):
                raise ValueError("Invalid release fixture")
            self.seed = _release_fixture.seed
        self.cm, self.n = cm, nworld
        self.owner = WarpContactEnv(cm, nworld)
        self.dt = self.owner.dt
        self.substeps = round(.10 / self.dt)
        self.decision_dt = self.substeps * self.dt
        self.horizon_steps = round(DURATION / self.decision_dt)
        self.max_ticks = self.substeps * self.horizon_steps
        self.stable_count = round(.5 / self.dt) + 1
        m = cm.native
        j = m.actuator_trnid[:, 0]
        self.names = tuple(m.joint(int(i)).name for i in j)
        self.qadr, self.vadr = m.jnt_qposadr[j], m.jnt_dofadr[j]
        self.ranges, self.gear = jp.asarray(m.jnt_range[j]), jp.asarray(m.actuator_gear[:, 0])
        self.lo, self.hi = jp.asarray(m.actuator_ctrlrange).T
        span, gains = residual_ranges(self.names)
        self.kp, self.kd = jp.asarray(gains).T
        self.leg = np.array([i for i, name in enumerate(self.names) if name.startswith("right_") and
                             any(k in name for k in ("hip", "knee", "ankle"))])
        self.drive = self.names.index("right_knee")
        # This reset's retained LF has about 0.6 mm/s slip headroom in Native.
        # Wider trims are not admitted by this small-landing contract.
        self.span = jp.asarray(span * .012).at[self.leg].set(.0006)
        self.action_map = jp.asarray(coordination_matrix(self.names, mode="identity"), dtype=jp.float32)
        self.base = jp.asarray(self.seed.qpos)[self.qadr]
        self.ff = jp.asarray(self.seed.torque)
        self.prior = jp.asarray(self.seed.prior)
        self.rot, self.origin = jp.asarray(self.seed.tread_rotation), jp.asarray(self.seed.tread_origin)
        self.tread_offset = jp.asarray(TOE_TREAD_OFFSET_M if cm.shoe == "toe-v1" else TREAD_OFFSET_M)
        self.shoe, self.body = int(cm.limb_geoms[RF]), int(cm.limb_bodies[RF])
        self.root_body = m.body("climber_root").id
        self.sole_depth = float(m.geom_size[self.shoe,2])
        self.targets = cm.source.copy()
        self.src_id, self.target_id = int(cm.source[RF]), int(cm.destinations[RF])
        self.targets[RF] = self.target_id
        self.owner.landing_pair = RF, self.target_id
        self.owner.landing_frame = self.origin,self.rot,self.tread_offset[:2]
        self.permitted = jp.asarray(np.eye(len(cm.hold_ids), dtype=bool)[self.targets])
        self.target_geom = m.geom(int(cm.hold_geoms[self.target_id])).name
        self.foot_rot = jp.asarray([canonical_geometry(cm.layout.scene.region(cm.hold_ids[h])).foot_surface_frame.rotation
                                    for h in self.targets[2:]])
        self.friction = jp.asarray([min(1.8, cm.layout.scene.region(cm.hold_ids[h]).friction) for h in self.targets[2:]])
        self.positive_action = jp.zeros(30).at[self.drive].set(.93)
        # qpos/qvel, refs, rate, sole pose and velocity, geom goals, forces, patches, loads/slip, grip state, clocks.
        self.goal_start = m.nq + m.nv + 2*m.nu + 12
        self.force_start = self.goal_start + 3
        self.observation_size = self.force_start + 12 + 8 + 7*2 + 4
        seed_bytes = np.r_[self.seed.qpos, self.seed.prior, self.seed.torque].astype("<f8").tobytes()
        self.contracts = dict(model_abi=dict(nq=m.nq, nv=m.nv, nu=m.nu, names=list(self.names), xml_sha256=cm.model_sha256),
            observation=dict(id="c_tread_landing_obs_v1", size=self.observation_size),
            action=dict(id="c_tread_rate_residual_v1", size=30, active=30, coordinates=[*self.names, "left_grip", "right_grip", "allocator_bias"],
                        span_rad=np.asarray(self.span).tolist(), descent_coordinate=self.drive), profile="baseline",
            environment=dict(task="whole_body_stance_v1", goal="landing", variant=cm.variant.value, layout=cm.layout.name,
                             side=side, dt=self.dt, cadence=self.decision_dt, contact=self.owner.contract["contract_sha256"],
                             seed_sha256=hashlib.sha256(seed_bytes).hexdigest(), duration_s=DURATION,
                             press_depth_m=PRESS_DEPTH_M, press_command_n=PRESS_CAP_N,
                             alignment_guard_id="three_epoch_full_tread_pose_v1"), GPU_source_preparation_intervals=0)
        self._initial = None
        self._live_bound = False
        self._step_jit = jax.jit(self._step)

    def _sole(self, d):
        sole = d.geom_xmat[:, self.shoe]
        center = d.geom_xpos[:, self.shoe] - self.sole_depth*sole[:, :, 2]
        return center, sole

    def _jac(self, d, center):
        body = self.body
        return point_jacobians(self.owner.ancestors[None, body:body+1], d.cdof, center[:, None],
                               d.subtree_com[:, self.root_body:self.root_body+1])[:, 0]

    def _gap(self, d, hold):
        return self.owner.gap(d, jp.full((self.n,1), hold), jp.array([RF]))[:,0]

    def _controller(self, d, ref, rate, height, press, trim, ff):
        pos = self.origin + (self.tread_offset + height[:, None]*jp.array([0.,0.,1.])) @ self.rot.T
        return self._pose_controller(d, ref, rate, pos, press, trim, ff)

    def _pose_controller(self, d, ref, rate, pos, press, trim, ff):
        center, sole = self._sole(d)
        error = jp.concatenate((pos-center, .12*sole_orientation_error(sole,self.rot)), axis=1)
        pos_jac = self._jac(d, center)[:, :, self.vadr[self.leg]]
        angular = d.cdof[:, self.vadr[self.leg], :3].transpose(0,2,1)
        jac = jp.concatenate((pos_jac, .12*angular), axis=1)
        jt = jac.transpose(0,2,1)
        delta = jp.linalg.solve(jt @ jac + 1e-5*jp.eye(len(self.leg)), jt @ error[...,None])[...,0]
        wanted = jp.broadcast_to(self.base, ref.shape).at[:,self.leg].set(d.qpos[:,self.qadr[self.leg]] + jp.clip(2.*delta,-.08,.08))
        wanted = jp.clip(wanted+trim,self.ranges[:,0],self.ranges[:,1])
        ref, rate, invalid = motor_reference(ref, rate, jp.clip(8.*(wanted-ref),-1.,1.), self.ranges, self.dt)
        tau = ff + self.kp*(ref-d.qpos[:,self.qadr])-self.kd*d.qvel[:,self.vadr]
        tau = tau.at[:,self.leg].add(-press[:,None]*jp.einsum("c,wcj->wj",self.rot[:,2],pos_jac))
        return ref, rate, invalid, jp.clip(tau/self.gear,self.lo,self.hi)

    def _guard(self, new, r, hover=False):
        valid = jp.ones(self.n, bool)
        restored = jp.ones(self.n, bool)
        outside = jp.zeros(self.n, bool)
        old_touch = jp.zeros(self.n, bool)
        touch = jp.zeros(self.n,bool)
        bad_tread = jp.zeros(self.n,bool)
        bad_alignment = jp.zeros(self.n,bool)
        normal = tangent = loaded_slip = slip = jp.zeros(self.n)
        for epoch in (r.applied, r.endpoint, r.current):
            valid &= (((epoch.hand_hold == self.targets[:2]) & epoch.grip_valid).all(1) & epoch.foot_support[:,0,self.targets[LF]])
            restored &= epoch.foot_support[:,1,self.target_id] & (epoch.contacts.normal_N[:,RF,self.target_id] >= LOAD_N)
            outside |= epoch.loaded_other | ((jp.linalg.norm(epoch.collision_world,axis=-1)>1e-6) & ~self.permitted).any((1,2))
            old_touch |= epoch.manifold_count[:,RF,self.src_id] > 0
            touch |= epoch.manifold_count[:,RF,self.target_id] > 0
            bad_tread |= epoch.landing[:,0] > 0
            bad_alignment |= (epoch.landing[:,4] > np.deg2rad(2.)) | (epoch.landing[:,5] > .003)
            normal = jp.maximum(normal,epoch.landing[:,1]); tangent = jp.maximum(tangent,epoch.landing[:,2])
            loaded_slip = jp.maximum(loaded_slip,epoch.landing[:,3])
            slip = jp.maximum(slip,epoch.contacts.slip_mps[:,LF,self.targets[LF]])
        d = new.data
        rom = ((d.qpos[:,self.qadr]<self.ranges[:,0]-1e-6) | (d.qpos[:,self.qadr]>self.ranges[:,1]+1e-6)).any(1)
        old_touch |= self._gap(d,self.src_id) <= .0002
        fail = jp.where(outside,2,jp.where(rom,3,jp.where(old_touch,5,jp.where(~valid,1,jp.where(bad_tread,6,0)))))
        if not hover:
            fail = jp.where((fail == 0) & bad_alignment,9,fail)
        else:
            fail = jp.where((fail == 0) & touch,6,fail)
        return fail, restored, touch, normal, tangent, loaded_slip, slip

    def _observe(self, s, epoch, ref, rate, ticks, stable, height, press_age):
        d = s.data
        center, sole = self._sole(d)
        pos = (center-self.origin) @ self.rot
        v = (self._jac(d,center) @ d.qvel[...,None])[...,0] @ self.rot
        force = epoch.collision_world[:,jp.arange(4),self.targets].at[:,:2].set(-epoch.load_world)
        feet = (slice(None),jp.arange(2,4),self.targets[2:])
        return jp.concatenate((d.qpos,d.qvel,ref-d.qpos[:,self.qadr],rate,100.*pos,
            (self.rot.T @ sole)[:,:,:2].reshape(self.n,6),100.*v,100.*jp.stack((height,self._gap(d,self.src_id),self._gap(d,self.target_id)),1),
            force.reshape(self.n,12)/850.,epoch.contacts.regions_N[feet].reshape(self.n,8)/850.,
            epoch.contacts.normal_N[feet]/850.,100.*epoch.contacts.slip_mps[feet],s.stamina,
            epoch.grip_valid,epoch.foot_support[:,jp.arange(2),self.targets[2:]],
            s.cooldown_s,s.violation_s,jp.stack((ticks/self.max_ticks,stable/self.stable_count,press_age, s.data.time*0.+1.),1)),axis=1)

    def _step(self, e, action):
        with jax.default_matmul_precision("highest"):
            valid = jp.isfinite(action).all(1)&(jp.abs(action)<=1.).all(1)
            reject = ~valid & ~e.done
            action = jp.where(valid[:,None],action,0.)
            trim = action[:,:27]*self.span
            bias = action[:,29]
            enabled = (jp.abs(bias)>.25)&~e.done
            d = e.dynamics.data
            corr, used = jax.lax.cond(enabled.any(),lambda: self._allocate(e.dynamics,
                self.owner.measure(d,e.dynamics.active_eq,d.qvel),jp.zeros((self.n,10)).at[:,7].set(bias),enabled),
                lambda: (jp.zeros_like(trim),jp.zeros(self.n,bool)))
            targets = jp.broadcast_to(jp.asarray(self.targets[:2]),(self.n,2))
            e = e._replace(reward=jp.zeros(self.n),elapsed=jp.zeros(self.n),done=e.done|reject,operational_abort=e.operational_abort|reject)

            def tick(_,cur):
                def live():
                    freeze = cur.done
                    old = cur.dynamics
                    p = cur.episode_metrics
                    old_height = cur.obs[:,self.goal_start] / 100.
                    press_age = cur.obs[:,-2]
                    height = jp.clip(old_height - .005*action[:,self.drive]*self.dt,-PRESS_DEPTH_M,.014)
                    press = jp.minimum(PRESS_CAP_N,30.*press_age)
                    ref, rate, invalid, ctrl = self._controller(old.data,cur.reference,cur.rate,height,press,trim,self.ff+.025*corr)
                    new,r = self.owner._step_impl(old,ctrl,jp.where(freeze[:,None],0.,action[:,27:29]),targets,"continuous")
                    reason,loaded,touch,normal,tangent,loaded_slip,slip = self._guard(new,r)
                    first = touch & (p[:,1]==0.)
                    reason = jp.where(invalid,3,jp.where((reason==0)&first&((normal>GUARD_SPEED)|(tangent>GUARD_SPEED)),7,reason))
                    reason = jp.where((reason==0)&(p[:,4]>0.)&~loaded,8,reason)
                    load = r.current.contacts.normal_N[:,RF,self.target_id]
                    press_age = jp.where((load>0.)|(press_age>0.),jp.minimum(press_age+self.dt,1.),0.)
                    angle = jp.maximum(jp.maximum(r.applied.landing[:,4],r.endpoint.landing[:,4]),r.current.landing[:,4])
                    stable = jp.where((reason==0)&~new.bad&loaded&(press>=PRESS_CAP_N)&self._calm(old.data)&self._calm(new.data),cur.stable_ticks+1,0)
                    success = stable>=self.stable_count
                    terminal = success|(reason!=0)
                    ticks = cur.ticks+1
                    done = terminal|new.bad|(ticks>=self.max_ticks)
                    work = (jp.abs(ctrl*self.gear*old.data.qvel[:,self.vadr])).sum(1)*self.dt
                    reward = jp.where(reason==0, .04*(old_height-height)/HOVER_M+.20*first+.25*(loaded&(p[:,4]==0.))+
                                      .3*self.dt*(stable>0)+success-.0007*work-.015*self.dt,-.75)
                    p = p.at[:,0].max(jp.maximum(stable-1,0)*self.dt).at[:,1].max(touch).at[:,2].set(jp.where(first,normal,p[:,2]))
                    p = p.at[:,3].set(jp.where(first,tangent,p[:,3])).at[:,4].max(loaded).at[:,5].set(load).at[:,6].max(load)
                    p = p.at[:,7].max(jp.maximum(loaded_slip,slip)).at[:,8].max(loaded_slip).at[:,9].add(work)
                    p = p.at[:,10].max(jp.linalg.norm(self._sole(new.data)[0]-self.sole_start,axis=1))
                    p = p.at[:,11].max(jp.linalg.norm(new.data.qpos[:,:3]-self.root_start,axis=1))
                    p = p.at[:,12].max(jp.linalg.norm(new.data.subtree_com[:,self.root_body]-self.com_start,axis=1))
                    p = p.at[:,13].max(angle).at[:,14].set((self.stamina_start-new.stamina).sum(1)).at[:,15].max(used)
                    obs = self._observe(new,r.current,ref,rate,ticks,stable,height,press_age)
                    dyn = new._replace(data=_mask_integration_fields(new.data,old.data,freeze),
                        **{k:_lanes(~freeze,getattr(new,k),getattr(old,k)) for k in new._fields[1:]})
                    nxt = Episode(dyn,ref,rate,cur.joints_at_reset,obs,ticks,stable,p,cur.reward+reward,cur.elapsed+self.dt,done,success,reason,new.bad,terminal)
                    return Episode(dyn,*(_lanes(~freeze,a,b) for a,b in zip(nxt[1:],cur[1:])))
                return jax.lax.cond(cur.done.all(),lambda:cur,live)
            return jax.lax.fori_loop(0,self.substeps,tick,e)

    def initial(self):
        if self._live_bound:
            raise ValueError("A live landing carrier cannot switch to training resets")
        if self._initial is not None:
            return self._initial
        s, ref, rate, epoch = self._settled_hover()
        self._initial = self._episode(s,epoch,ref,rate)
        self.contracts["GPU_source_preparation_intervals"] = self.n*round(1.8/self.dt)
        return self._initial

    def _settled_hover(self):
        s = self.owner.reset(self.seed.qpos)
        ref = jp.broadcast_to(self.base,(self.n,27))
        z = jp.zeros(self.n); height = jp.full(self.n,HOVER_M)
        targets = jp.broadcast_to(jp.asarray(self.targets[:2]),(self.n,2))

        @jax.jit
        def admit(s):
            def advance(i,c):
                dyn,ref,rate,_,failed,calm = c
                u = jp.minimum(i*self.dt/.5,1.)
                ff = self.prior+u*u*(3.-2.*u)*(self.ff-self.prior)
                ref,rate,invalid,ctrl = self._controller(dyn.data,ref,rate,height,z,jp.zeros_like(ref),ff)
                ctrl = jp.where(i==0,jp.clip(self.prior/self.gear,self.lo,self.hi),ctrl)
                new,r = self.owner._step_impl(dyn,ctrl,jp.full((self.n,2),i==0,jp.int32),targets,"hybrid")
                reason,*_ = self._guard(new,r,hover=True)
                fail = jp.where(new.bad|invalid,4,reason)
                failed = jp.where(failed==0,jp.where(fail!=0,(i+1)*10+fail,0),failed)
                qualified = self._hover_pose(new.data) & self._calm(dyn.data)
                for epoch in (r.applied,r.endpoint,r.current):
                    qualified &= ((epoch.landing[:,4] <= np.deg2rad(2.)) & (epoch.landing[:,5] <= .003)
                                  & (epoch.landing[:,6] <= .005))
                return new,ref,rate,r.current,failed,jp.where((fail==0)&qualified,calm+1,0)
            return jax.lax.fori_loop(0,round(1.8/self.dt),advance,
                (s,ref,jp.zeros_like(ref),self.owner.measure(s.data,s.active_eq,s.data.qvel),jp.zeros(self.n,jp.int32),jp.zeros(self.n,jp.int32)))
        with jax.default_matmul_precision("highest"):
            s,ref,rate,epoch,failed,calm = admit(s)
        if bool((failed!=0).any()) or bool((calm<round(.2/self.dt)).any()):
            raise ValueError(f"C Warp hover rejected: first_tick={np.asarray(failed)//10}, reason={np.asarray(failed)%10}, "
                             f"calm_ticks={np.asarray(calm)}, gap_mm={1000*np.asarray(self._gap(s.data,self.target_id))}, "
                             f"sole_tread_mm={1000*np.asarray((self._sole(s.data)[0]-self.origin)@self.rot)}")
        return s, ref, rate, epoch

    def reset_done(self, state):
        if self._live_bound or self._initial is None:
            raise ValueError("Landing autoreset requires a prepared training carrier")
        return UnifiedLearningEnv.reset_done(self, state)

    def _hover_pose(self, d):
        center, sole = self._sole(d)
        local = (center-self.origin)@self.rot
        return ((jp.abs(self._gap(d,self.target_id)-HOVER_M)<=.0015)&self._calm(d)
                &(jp.linalg.norm(local[:,:2]-self.tread_offset[:2],axis=1)<=.003)
                &(sole[:,:,2]@self.rot[:,2]>=np.cos(.035)))

    def _episode(self,s,epoch,ref,rate):
        self.sole_start = self._sole(s.data)[0]
        self.root_start,self.com_start,self.stamina_start = s.data.qpos[:,:3],s.data.subtree_com[:,self.root_body],s.stamina
        i,b,z = jp.zeros(self.n,jp.int32),jp.zeros(self.n,bool),jp.zeros(self.n)
        obs = self._observe(s,epoch,ref,rate,i,i,jp.full(self.n,HOVER_M),z)
        p = jp.zeros((self.n,len(self.metric_names)))
        return Episode(s,ref,rate,ref,obs,i,i,p,z,z,b,b,i,b,b)

    def bind_live_hover(self, owner, dynamics, reference, rate, *, moving, source, destination):
        """Bind a live, already-dwelled hover; no reset, attachment, or motion.

        A fresh carrier must own the same compiled batched physics. The caller
        is responsible for continuous clearance history and the approach phase.
        """
        if owner is not self.owner or self._initial is not None or self._live_bound:
            raise ValueError("Live binding requires a fresh carrier and its exact physics owner")
        if (moving,source,destination) != ("RIGHT_FOOT",self.cm.hold_ids[self.src_id], self.cm.hold_ids[self.target_id]):
            raise ValueError("This carrier is calibrated only for its named high-step right-foot option")
        ref, rate = jp.asarray(reference),jp.asarray(rate)
        if (ref.shape != (self.n,27) or rate.shape != ref.shape or not bool((jp.isfinite(ref)&jp.isfinite(rate)).all())
                or not bool(((ref>=self.ranges[:,0])&(ref<=self.ranges[:,1])&(jp.abs(rate)<=.5)).all())):
            raise ValueError("Live binding needs finite bounded motor reference and rate")
        d = dynamics.data
        if d.qpos.shape != (self.n,self.cm.native.nq) or not bool(
                ((d.qfrc_applied == 0).all() & (d.xfrc_applied == 0).all())):
            raise ValueError("Live hover must match the carrier shape and have no external inputs")
        epoch = owner.measure(d,dynamics.active_eq,d.qvel)
        valid = (((epoch.hand_hold==self.targets[:2])&epoch.grip_valid).all(1)&epoch.foot_support[:,0,self.targets[LF]])
        valid &= (dynamics.support_s[:,jp.arange(3),self.targets[:3]]>=.2).all(1)
        valid &= ~(epoch.loaded_other | ((jp.linalg.norm(epoch.collision_world,axis=-1)>1e-6)&~self.permitted).any((1,2)))
        valid &= ~dynamics.bad & ~epoch.bad & self._hover_pose(d) & (self._gap(d,self.src_id)>.0002)
        valid &= (epoch.landing[:,4] <= np.deg2rad(2.)) & (epoch.landing[:,6] <= .005)
        valid &= (epoch.manifold_count[:,RF,self.src_id]==0)&(epoch.manifold_count[:,RF,self.target_id]==0)
        if not bool(valid.all()):
            raise ValueError("Live state is not an admissible three-support hover")
        episode = self._episode(dynamics,epoch,ref,rate)
        self._live_bound = True
        return episode

    def live_outcome(self, episode):
        """Return live endpoint and measured outcome without invoking autoreset."""
        if not bool(episode.done.all()):
            raise ValueError("Landing still active")
        s = episode.dynamics
        # Re-forward derived fields after mixed-lane integration freezing.
        d = self.owner.forward(s.data.replace(eq_active=self.owner._flags(s.active_eq)),s.anchors)
        s = s._replace(data=d)
        epoch = self.owner.measure(d,s.active_eq,d.qvel)
        return dict(dynamics=s, reference=episode.reference, rate=episode.rate, hand_holds=epoch.hand_hold,
                    foot_support=epoch.foot_support, success=episode.success,
                    operational_abort=episode.operational_abort|epoch.bad, failure=episode.failure,
                    duration_s=episode.ticks*self.dt, work_j=episode.episode_metrics[:,9],
                    stamina_change=s.stamina-self.stamina_start, stable_s=episode.episode_metrics[:,0])

    def trace_fields(self,state):
        d = state.dynamics.data
        i = self.force_start
        return dict(force_world_N=state.obs[:,i:i+12].reshape(self.n,4,3)*850.,
                    foot_bands_N=state.obs[:,i+12:i+20].reshape(self.n,2,4)*850.,
                    peak_support_slip_mps=state.episode_metrics[:,7], root_displacement_m=d.qpos[:,:3]-self.root_start,
                    com_displacement_m=d.subtree_com[:,self.root_body]-self.com_start,
                    destination_normal_N=state.episode_metrics[:,5])
