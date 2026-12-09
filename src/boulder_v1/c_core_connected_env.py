"""Connected qualification under the versioned contact and live-state contracts."""
import jax
import jax.numpy as jp
import numpy as np

from .c_connected_env import CConnectedEnv
from .c_contact_acceptance import FUNCTIONAL_BW, VERSION, landing_checks, registered
from .c_landing_env import RF
from .c_live_skill import ArtifactProvenance, SkillRequest, bind_live_skill, capture_live_endpoint
from .c_release_env import CLEAR, ReleaseEpisode
from .unified_gpu import Step


class CCoreConnectedEnv(CConnectedEnv):
    """Same physical controller/plant, stricter qualification; not a v1 resume."""
    core_acceptance = True
    metric_names = (*CConnectedEnv.metric_names, "destination_loaded_latch", "evaluated_phase", "peak_touch_closing_mps")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.owner.measure_tread_kinematics = True
        # The tread center is defined by geometry, not by steady tracking error
        # or the commanded pressure offset. Keep the v1 motor aim unchanged.
        self.dest = jp.asarray(self.fixture.destination_frame.position)
        self.contracts["environment"].update(physical_acceptance=VERSION, registration="tread_center",
            destination_stabilization="post_ramp_all_epochs", backend="mjx-warp", measurement_schema="c_connected_physical_v2")
        self.contracts["observation"]["id"] = "c_contact_aware_transfer_obs_v2"
        self._live_bound_core = False

    def _landing_checks(self, r, was_loaded, allowed):
        return landing_checks(jp, (r.applied.tread_kinematics,r.endpoint.tread_kinematics,r.current.tread_kinematics),
                              0 if self.reverse_roles else 1,self.dest,self.rot,was_loaded,allowed)

    def _restore(self, s, old, idx, key, mask):
        ep = super()._restore(s,old,idx,key,mask)
        dyn = ep.dynamics
        epoch = self.owner.measure(dyn.data,dyn.active_eq,dyn.data.qvel)
        false = jp.zeros(self.n,bool)
        reason, *_ = self._frames(dyn,Step(epoch,epoch,epoch,None,None,None,None),~false,false)
        invalid = mask & ((reason!=0) | ~epoch.foot_support[:,1,self.source])
        return ep._replace(dynamics=dyn._replace(bad=dyn.bad|invalid),
                           operational_abort=ep.operational_abort|invalid,done=ep.done|invalid)

    def initial(self):
        if self._live_bound_core:
            raise ValueError("Live-bound skills do not have an initial reset bank")
        return super().initial()

    def reset_done(self, ep):
        if self._live_bound_core:
            raise ValueError("Live-bound skills do not support autoreset")
        return super().reset_done(ep)

    def bind_transfer(self, ep, *, moving_limb, target_hold, supports, capability, endpoint):
        """Only the measured RF return is supported; other role requests fail closed."""
        return self.bind_return(ep,SkillRequest("connected_return",moving_limb,self.cm.hold_ids[self.destination],
                                               target_hold,tuple(supports),capability),endpoint=endpoint)

    def bind_return(self, ep, request, *, endpoint):
        if (request.kind!="connected_return" or request.source_hold!=self.cm.hold_ids[self.destination]
                or self._live_bound_core):
            raise ValueError("Unsupported live connected handoff")
        bound = self._return_carrier(ep,moving_limb=request.moving_limb,target_hold=request.destination_hold,
                                     supports=request.retained_holds,capability=request.capability)
        bound._live_bound_core = True
        bound._initial = bound._bank = bound._restore_jit = None
        bound.dest = jp.asarray(self.fixture.source_frame.position)
        if (endpoint.owner is not self.owner or endpoint.dynamics is not ep.dynamics or
                endpoint.reference is not ep.reference or endpoint.rate is not ep.rate):
            raise ValueError("The return must use the live endpoint of the completed skill")

        def admit(fresh):
            s, e = fresh.endpoint.dynamics,fresh.epoch
            z = jp.zeros(self.n)
            i = jp.zeros(self.n,jp.int32)
            b = jp.zeros(self.n,bool)
            reason, raw, gap, man, _, lf, _, hand = bound._frames(s,Step(e,e,e,None,None,None,None),~b,b)
            load = raw[0,:,0]
            # A historical success flag is not an admission predicate.
            reg = registered(jp,e.tread_kinematics.sole_center,e.tread_kinematics.sole_rotation,self.dest,self.rot)
            if not bool(((reason==0)&e.foot_support[:,1,bound.source]&(load>=FUNCTIONAL_BW*self.bw)&
                         reg&self._calm(s.data)&(gap[0,:,1]>CLEAR)).all()):
                raise ValueError("Fresh endpoint does not satisfy stabilized source entry")
            press = 108. * jp.clip(ep.task.progress,0.,1.)  # full ramp at v2 success
            t = ep.task._replace(f0=load,initial_load=load,initial_press=press,start=self._sole(s.data)[0],
                lf_point_local=self._lf_local(s.data,e),progress=z,lift=z,phase=i,unload_ticks=i,separated=b,best_unload=z)
            p = jp.zeros_like(ep.episode_metrics).at[:,0].set(t.case).at[:,2:6].set(jp.broadcast_to(load[:,None],(self.n,4)))
            p = p.at[:,6].set(gap[0,:,0]).at[:,7].set(man[0,:,0]).at[:,9].set(lf[0]).at[:,23].set(hand[0])
            clearance=bound._lf_wall_gap(s.data)
            p = p.at[:,24].set(clearance).at[:,25].set(clearance).at[:,26].set(1.)
            obs = bound._observations(s,e,ep.reference,ep.rate,i,i,t)
            return ReleaseEpisode(s,ep.reference,ep.rate,s.data.qpos[:,self.qadr],obs,i,i,p,z,z,b,b,i,b,b,t)

        return bind_live_skill(bound,endpoint,admit=admit,request=request)

    def start_live(self):
        """Admit one prepared source batch, then run to outcome without resets."""
        ep = self.initial()
        token = capture_live_endpoint(self.owner,ep.dynamics,ep.reference,ep.rate,
                                      provenance=ArtifactProvenance("live","connected source admission"))
        request = SkillRequest(self.family,"RIGHT_FOOT",self.cm.hold_ids[self.source],self.cm.hold_ids[self.destination],
                               tuple(self.cm.hold_ids[i] for i in self.targets[:3]),self.cm.profile.name)
        def admit(fresh):
            s,e = fresh.endpoint.dynamics,fresh.epoch
            b = jp.zeros(self.n,bool)
            reason, *_ = self._frames(s,Step(e,e,e,None,None,None,None),~b,b)
            if not bool(((reason==0)&e.foot_support[:,1,self.source]).all()):
                raise ValueError("Prepared source was not valid at live bind")
            return ep._replace(dynamics=s,obs=self._observations(s,e,ep.reference,ep.rate,ep.ticks,ep.stable_ticks,ep.task))
        return bind_live_skill(self,token,admit=admit,request=request)

    def trace_fields(self, s):
        fields = super().trace_fields(s)
        fields.pop("force_world_N")  # The v1 RF vector is a source-only observation.
        fields["source_destination_rf_normal_N"] = s.episode_metrics[:,[4,21]]
        fields["foot_normal_N"] = s.episode_metrics[:,[9,4]].at[:,1].add(s.episode_metrics[:,21])
        fields["evaluated_phase"] = s.episode_metrics[:,37]
        return fields
