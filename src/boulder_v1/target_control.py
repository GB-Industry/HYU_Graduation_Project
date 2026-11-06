"""Target-control contracts and motor-only support intent. No execution on import.

Historical Native controls are positive witnesses, not fresh qualification of a
new controller or a GPU ABI. In particular, reference targets are not live poses.
"""
from dataclasses import dataclass
import math
import numpy as np

ABI = "boulder_target_motor_v1"
CONTROLLER = "measured_posture_policy_support_intent_v1"


def foot_waypoints(source, target, *, clearance=.05, compression=.0003):
    """Reference points only: both transit endpoints clear the HIGHER hold."""
    source, target = np.asarray(source, float), np.asarray(target, float)
    if (source.shape != (3,) or target.shape != (3,) or not np.isfinite([source,target]).all()
            or not 0 < clearance <= .1 or not 0 <= compression < .001):
        raise ValueError("Require finite foot points and unchanged sub-mm compliance envelope")
    lift, cross, landing = source.copy(), target.copy(), target.copy()
    lift[2] = cross[2] = max(source[2], target[2]) + clearance
    landing[2] -= compression
    return lift, cross, landing


@dataclass(frozen=True)
class FootTarget:
    source: str
    target: str
    position_tolerance_m: float = .01
    acquisition_s: float = .1
    loading_s: float = 2.
    readiness_s: float = .5

    def __post_init__(self):
        if not self.source or not self.target or self.source == self.target:
            raise ValueError("A transfer must name a distinct real target hold")
        if (not 0 < self.position_tolerance_m <= .01 or self.acquisition_s < .1
                or self.loading_s < 2. or self.readiness_s < .5
                or not all(math.isfinite(v) for v in (self.position_tolerance_m,self.acquisition_s,self.loading_s,self.readiness_s))):
            raise ValueError("Do not weaken grounded transfer criteria")

    def assess(self, evidence):
        """Evidence supplied by the physical owner, never guide time or reward."""
        required = ("measurement_valid","limits_valid","other_supports_valid","friction_valid",
            "history_preserved","both_epoch_loading_attested","source_separated")
        reasons = [key for key in required if evidence.get(key) is not True]
        if evidence.get("operational_abort") is not False: reasons.append("operational_abort_or_unknown")
        if evidence.get("physical_failure") is not False: reasons.append("physical_failure_or_unknown")
        if evidence.get("target_hold") != self.target: reasons.append("wrong_target")
        if evidence.get("foot_attachments") != 0: reasons.append("foot_attachment")
        for key,minimum in (("acquisition_s",self.acquisition_s),("loading_s",self.loading_s),("readiness_s",self.readiness_s)):
            value=evidence.get(key)
            if type(value) not in (int,float) or not math.isfinite(value) or value+1e-10<minimum:reasons.append(key)
        for key,limit in (("target_error_m",self.position_tolerance_m),("slip_m_s",.01)):
            value=evidence.get(key)
            if type(value) not in (int,float) or not math.isfinite(value) or not 0<=value<=limit:reasons.append(key)
        for key in ("applied_normal_N","endpoint_normal_N"):
            value=evidence.get(key)
            if type(value) not in (int,float) or not math.isfinite(value) or value<=5.:reasons.append(key)
        return dict(qualified=not reasons,reasons=reasons,scope="grounded target transfer, not clearance or imitation accuracy")


def integrate_support_intent(fraction, request, elapsed_s, *, maximum_rate=1., xp=np):
    """Zero request holds allocation intent. No phase/age-driven unloading."""
    return xp.clip(fraction+maximum_rate*elapsed_s*request,0.,1.)


class PolicySupportController:
    """Candidate Native prior using the existing constrained motor allocator.

    Foot action channel 25 is allocation-intent RATE, not a foot attachment.
    This new ABI is not supplied by historical foot grip labels. Fresh physical
    positive/zero controls are required before it becomes a training backend.
    """
    def __init__(self, *, initial_time_s, estimate=None):
        if not math.isfinite(initial_time_s) or initial_time_s<0:raise ValueError("Invalid native clock")
        self.time_s=float(initial_time_s);self.fraction=1.;self.request=0.;self.estimate=estimate
        self.owner=None

    def _advance(self, time_s):
        elapsed=float(time_s)-self.time_s
        if not math.isfinite(elapsed) or not -1e-10<=elapsed<=.0200000001:
            raise ValueError("Support intent requires contiguous native/decision clocks")
        self.fraction=float(integrate_support_intent(self.fraction,self.request,max(0.,elapsed)))
        self.time_s=float(time_s)

    def set_request(self, request, time_s):
        if type(request) not in (int,float) or not math.isfinite(request) or not -1<=request<=1:
            raise ValueError("Allocation intent must be bounded and finite")
        self._advance(time_s);self.request=float(request)

    def __call__(self, env, endpoint):
        binding=(env.model,env.data,env.manager,env.reference)
        if self.owner is None:self.owner=binding
        if any(a is not b for a,b in zip(self.owner,binding)):raise ValueError("Do not reuse support history across owners/resets")
        if env.goal is None or not env.goal[0].is_foot:raise ValueError("Foot support candidate only")
        self._advance(env.data.time)
        moving,target=env.goal
        snapshot=env.manager.foot_sensor.measure(env.model,endpoint,env.scene,fresh=False)
        contacts={l:h for l,h in env.manager.contact_configuration().items() if l.is_hand}
        for limb,hold in env.contact_intent.items():
            if limb.is_foot and limb!=moving and env._valid_foot(snapshot[limb],hold):contacts[limb]=hold
        if len(contacts)<3:raise ValueError("No admissible three-contact stabilization base")
        foot=snapshot[moving];source=env._sources[moving]
        selected=target if env._separated else source
        # Low-force touchdown can request MOTOR loading; it earns no support
        # credit until the physical owner observes >5 N in both epochs.
        touching=any(c.region_id==selected and c.admissible for c in foot.contacts)
        def allocation(required):
            points={l:np.mean([c.point for c in snapshot[l].contacts if c.admissible and c.region_id==h],axis=0)
                for l,h in required.items() if l.is_foot}
            estimator=self.estimate
            if estimator is None:
                from .motion_support import estimate_support_torques
                estimator=estimate_support_torques
            return estimator(env.model,env.scene,env.profile,endpoint.qpos,required,foot_points=points,
                **env.manager._capacity_kwargs(required),allocation_mode="constrained")["torques_Nm"]
        if self.fraction>=1. and touching:return allocation(contacts|{moving:selected})
        low=allocation(contacts)
        if not touching or self.fraction<=0.:return low
        high=allocation(contacts|{moving:selected})
        return {name:(1.-self.fraction)*low[name]+self.fraction*high[name] for name in low}


def partial_imitation_mse(prediction, labels, label_mask, *, xp=np):
    """Historical foot channel 25 was ignored grip intent, not support intent."""
    weight=xp.broadcast_to(xp.asarray(label_mask),prediction.shape)
    return xp.sum(xp.square(prediction-labels)*weight)/xp.maximum(xp.sum(weight),1.)


def pack_target_observation(values,*,batched=False):
    """One declared layout for live candidate and partial historical imitation."""
    from .motor_skill import OBSERVATION_SHAPES
    fields=[(k,s) for k,s in OBSERVATION_SHAPES.items() if k!="clocks"]+[("support_intent_state",(3,))]
    pieces=[];layout={};offset=0
    for key,shape in fields:
        value=np.asarray(values[key],np.float32)
        if value.shape[-len(shape):]!=shape or not np.isfinite(value).all():raise ValueError("Invalid target observation "+key)
        count=int(np.prod(shape));pieces.append(value.reshape((-1,count)) if batched else value.reshape(count))
        layout[key]=(offset,offset+count);offset+=count
    return np.concatenate(pieces,axis=-1),layout


class TargetControlEpisode:
    """Candidate goal-conditioned Native LL owner, not a qualified new skill.

    The same stabilization/support dynamics serve teacher, scratch, BC and
    residual controls. Only the teacher requests guide motion; zero action holds
    the source reference and allocation intent. Fresh controls must establish
    that this produces a real target transfer before any sustained PPO admission.
    """
    action_abi=ABI

    def __init__(self,env,guide,budget,goal):
        self.env,self.guide,self.budget,self.goal=env,guide,budget,goal
        self.control=None;self.last_obs=None;self.done=True
        self.reset_attempted=False

    def _guard(self):
        if getattr(self.budget,"native_guard_installed",False) is not True:raise PermissionError("No new metered physical authority")

    def _observation(self,raw,request):
        obs={k:np.asarray(v).copy() for k,v in raw.items() if k!="clocks"}
        obs["previous_action"][-1]=request
        obs["support_intent_state"]=np.array([self.control.fraction,self.control.request,1.],np.float32)
        return obs

    def reset(self):
        self._guard()
        if self.reset_attempted:raise ValueError("A fresh owner is required for another source episode")
        self.reset_attempted=True
        raw,info=self.env.reset()
        if self.env.mode!="first_foot" or self.env.goal[1]!=self.goal.target or self.env._sources[self.env.goal[0]]!=self.goal.source:
            raise ValueError("Task/model target differs from requested positive-control task")
        self.control=PolicySupportController(initial_time_s=float(self.env.data.time))
        self.env.feedforward_provider=self.control
        self.last_obs=self._observation(raw,0.);self.done=False
        return self.last_obs,info

    def teacher_action(self):
        self._guard()
        if self.done:raise ValueError("No admitted candidate episode")
        action=np.asarray(self.guide.action(self.env)).copy()
        # An explicit expert support-intent LABEL, not hidden policy dynamics.
        # Qualification of these new full-action labels still requires execution.
        phases={e["phase"]:e["time_s"] for e in self.guide.events[0] if "phase" in e}
        time=self.guide.time(self.env,self.env.spec.policy_period_s)
        if self.env._separated:
            since=self.env._touchdown_time
            t=0. if since is None else np.clip((self.env.data.time-since)/2.,0.,1.)
            fraction=t*t*t*(10.-15.*t+6.*t*t)
        else:
            t=np.clip((time-phases["UNLOAD"])/(phases["LIFT"]-phases["UNLOAD"]),0.,1.)
            fraction=1.-t*t*t*(10.-15.*t+6.*t*t)
        action[-1]=np.clip((fraction-self.control.fraction)/self.env.spec.policy_period_s,-1.,1.)
        return action.astype(np.float32)

    def step(self,action):
        self._guard()
        if self.done:raise ValueError("Candidate termination is sticky")
        value=np.asarray(action,float)
        if value.shape!=(26,) or not np.isfinite(value).all() or np.any(np.abs(value)>1):raise ValueError("Invalid candidate action")
        self.control.set_request(float(value[-1]),float(self.env.data.time))
        motor_action=value.copy();motor_action[-1]=0.  # Old owner foot grip bit is ignored.
        self.done=True  # Operational exceptions cannot become trainable failures.
        raw,_,terminated,truncated,info=self.env.step(motor_action)
        if (truncated or not info["observation_valid"] or not info["cost_measurement_valid"]
                or not math.isfinite(info["elapsed_s"]) or info["elapsed_s"]<=0):
            raise RuntimeError("No valid physical transition")
        self.control._advance(self.env.data.time)
        obs=self._observation(raw,float(value[-1]));limb=2
        error=float(np.linalg.norm(obs["target_relative"]-obs["end_effector_relative"][limb]))
        qualified=False;assessment=None
        if info["physical_success"]:
            from .schema import Limb
            measured=self.env.manager.foot_sensor.measure(self.env.model,self.env.data,self.env.scene,fresh=False)[Limb.LEFT_FOOT]
            loading=float(self.env.data.time-self.env._support_times[Limb.LEFT_FOOT])
            evidence=dict(measurement_valid=measured.measurement_valid,limits_valid=not info["physical_failure"],
                other_supports_valid=True,friction_valid=all(c.admissible for c in measured.contacts if c.normal_force>1e-8),
                history_preserved=True,both_epoch_loading_attested=True,source_separated=self.env._separated,
                operational_abort=False,physical_failure=info["physical_failure"],target_hold=self.env.contact_intent[Limb.LEFT_FOOT],
                foot_attachments=0,acquisition_s=loading,loading_s=loading,readiness_s=info["readiness"]["duration"],
                target_error_m=error,slip_m_s=measured.tangential_speed,applied_normal_N=measured.normal_force,
                endpoint_normal_N=float(obs["foot_state"][0,0]))
            assessment=self.goal.assess(evidence);qualified=assessment["qualified"]
        previous_error=float(np.linalg.norm(self.last_obs["target_relative"]-self.last_obs["end_effector_relative"][limb]))
        elapsed=info["elapsed_s"];terminal=bool(terminated or qualified)
        next_potential=0. if terminal else -error
        reward=5.*(.999**(elapsed/.02)*next_potential+previous_error)-.05*elapsed-.001*info["measured_costs"]["work_absolute_J"]
        if terminal:reward+=5. if qualified else -5.
        self.last_obs=obs;self.done=terminal
        return obs,reward,terminal,False,info|dict(candidate_abi=ABI,candidate_requested_action=value.copy(),
            task_contract_qualified=qualified,task_contract=assessment,target_error_m=error,
            physical_success=qualified,native_owner_success=info["physical_success"],
            qualification="candidate_controller_requires_fresh_positive_zero_wrong_target_controls")


def prepare_target_control(library,domain,budget):
    from .hybrid_options import build_current_owner
    env,guide,_=build_current_owner(library,domain,budget,mode="first_foot")
    return TargetControlEpisode(env,guide,budget,FootTarget("left_foot","foot_target"))
