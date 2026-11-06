"""Capability-aware Contact Graph over evidence-bound Native hybrid options.

No simulation on import/load. Live execution requires the Native owner's global
meter. Contact nodes do NOT restore solver, reference, guide or fatigue history.
Learned LL replacements share the same grounded option boundary, not a clearance
prefix. This library does not wait for learned LL qualification to develop HL.
"""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import uuid
import numpy as np

from .native_skill_evidence import load_witness,LIMBS,SOURCE,ROUTE,CAPABILITIES,rotation,sha

ABI="boulder_hybrid_contact_options_v1"
HOLD_IDS=(*SOURCE,"foot_target","reach_target","right_foot_target","left_reach_target")


def fingerprint(sources):
    pins={p:h for p,h in sources.items() if p.startswith("src/boulder_v1/")}
    return hashlib.sha256(json.dumps(pins,sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class GraphState:
    domain: str
    contacts: tuple
    cursor: int
    ready: bool
    busy: bool
    terminal: bool
    owner_token: str
    observation: dict


class HybridOptionLibrary:
    def __init__(self,witnesses):
        self.witnesses={w["domain"]:w for w in witnesses}
        if not self.witnesses or len(self.witnesses)!=len(witnesses):raise ValueError("Require unique evidence domains")
        self.holds=HOLD_IDS;self.action_size=4*len(self.holds)+1;self.continue_action=self.action_size-1

    @classmethod
    def load(cls,root,catalog=None):
        root=Path(root);catalog=root/"configs/macro2_hybrid_options_v1.json" if catalog is None else Path(catalog)
        spec=json.loads(catalog.read_text())
        if spec["schema"]!="boulder_native_hybrid_library_v1" or tuple(spec["holds"])!=HOLD_IDS:raise ValueError("Wrong library ABI")
        return cls([load_witness(root,s) for s in spec["witnesses"]])

    def action(self,limb,target):return int(limb)*len(self.holds)+self.holds.index(target)

    def mask(self,state):
        mask=np.zeros(self.action_size,bool)
        if state.terminal:return mask
        if state.busy:mask[self.continue_action]=True;return mask
        witness=self.witnesses.get(state.domain)
        if witness is None or not state.ready or not state.owner_token:return mask
        for option in witness["options"]:
            if state.cursor==option["index"] and tuple(state.contacts)==tuple(option["source"]):
                mask[self.action(option["limb"],option["target"])]=True
        return mask

    def observation(self,state,*,profile_conditioned=True):
        w=self.witnesses[state.domain];obs=state.observation;parts=[];layout={};offset=0
        # Exclude LL's next fixed-route goal, absolute clocks and guide cursor:
        # leaking those would turn route imitation into a spurious HL result.
        fields=("joint_position","joint_velocity","root_orientation_6d","root_velocity","gravity_body",
            "reference_position","reference_velocity","hand_state","foot_state","contact_frames_relative",
            "end_effector_relative","contact_timers","measurement_valid")
        for name in fields:
            value=np.array(obs[name],np.float32,copy=True)
            if name=="hand_state" and not profile_conditioned:value[:,1]=0.  # Explicit current grip capacity is also a capability input.
            values=value.ravel()
            if not np.isfinite(values).all():raise ValueError("Unavailable physical HL observation")
            parts.append(values);layout[name]=(offset,offset+len(values));offset+=len(values)
        profile=np.array(w["capabilities"],np.float32) if profile_conditioned else np.zeros(len(CAPABILITIES),np.float32)
        parts.append(profile);layout["profile"]=(offset,offset+len(profile));offset+=len(profile)
        node=np.zeros((4,len(self.holds)),np.float32)
        for limb,hold in enumerate(state.contacts):node[limb,self.holds.index(hold)]=1.
        parts.append(node.ravel());layout["contacts"]=(offset,offset+node.size);offset+=node.size
        anchor=0 if state.contacts[0]==SOURCE[0] else 1
        r=rotation(obs["root_orientation_6d"])
        root=np.asarray(w["hold_positions"][state.contacts[anchor]])-r@obs["contact_frames_relative"][anchor,:3]
        relative=np.array([w["hold_positions"][h] for h in self.holds])-root
        parts.append(relative.astype(np.float32).ravel());layout["hold_geometry"]=(offset,offset+relative.size);offset+=relative.size
        mask=self.mask(state);parts.append(mask.astype(np.float32));layout["mask"]=(offset,offset+len(mask))
        return np.concatenate(parts),mask,layout

    def rule_action(self,state):
        mask=self.mask(state)
        if not mask.any():raise ValueError("No qualified option; do not fabricate a physical WAIT")
        if state.busy:return self.continue_action
        goal=tuple(target for _,target in sorted(ROUTE))
        candidates=[]
        for option in self.witnesses[state.domain]["options"]:
            a=self.action(option["limb"],option["target"])
            if mask[a]:candidates.append((sum(x==y for x,y in zip(option["destination"],goal)),-a,a))
        return max(candidates)[2]

    def readiness(self,domain=None):
        branches=[];domains={}
        for name,w in self.witnesses.items():
            local=[]
            for option in w["options"]:
                local.append(len({(o["limb"],o["target"]) for o in w["options"]
                    if o["source"]==option["source"] and o["index"]==option["index"]}))
            domains[name]=max(local,default=0)
            if domain is None or domain==name:branches.extend(local)
        return dict(hybrid_LL_required_not_learned_LL=True,historical_options=sum(len(w["options"]) for w in self.witnesses.values()),
            maximum_qualified_out_degree=max(branches,default=0),meaningful_planning_qualified=max(branches,default=0)>=2,
            domain_out_degree=domains,
            learned_replacement_required_for_HL=False,
            scope="Current evidence is a chain. Synthetic forks test code, not physical planning or capability benefit.")


class NativeHybridSession:
    """Wrap ONE live owner/guide across options; never reset at graph nodes."""
    def __init__(self,library,domain,env,guide,budget,*,runtime_source_fingerprint,allow_revalidation=False):
        self.library,self.domain,self.env,self.guide,self.budget=library,domain,env,guide,budget
        w=library.witnesses[domain]
        self.current_implementation_qualified=runtime_source_fingerprint==fingerprint(w["source_pins"])
        if not self.current_implementation_qualified and not allow_revalidation:
            raise ValueError("Historical success does not qualify changed controller source")
        self.token=uuid.uuid4().hex
        self.obs=None;self.ready=False;self.active=None;self.expected_time=None;self.terminal=False
        self.expected_binding=None;self.expected_reference=None

    def _abort(self):
        self.terminal=True;self.ready=False;self.active=None

    def _capture_boundary(self):
        self.expected_binding=(self.env.model,self.env.data,self.env.manager,self.env.reference,self.guide)
        self.expected_reference=(np.array(self.env.q_ref,copy=True),np.array(self.env.qd_ref,copy=True))

    def _check_boundary(self):
        if self.expected_binding is None:return
        binding=(self.env.model,self.env.data,self.env.manager,self.env.reference,self.guide)
        if (any(a is not b for a,b in zip(binding,self.expected_binding))
                or not np.array_equal(self.env.q_ref,self.expected_reference[0])
                or not np.array_equal(self.env.qd_ref,self.expected_reference[1])):
            self._abort();raise ValueError("Live owner/reference history changed outside option execution")

    def _guard(self):
        if getattr(self.budget,"native_guard_installed",False) is not True:raise PermissionError("Native physical execution is not authorized/metered")
        if self.expected_time is not None and (not math.isfinite(float(self.env.data.time))
                or abs(float(self.env.data.time)-self.expected_time)>1e-10):
            self._abort()
            raise ValueError("Live owner advanced outside option session")
        self._check_boundary()
        config=self.library.witnesses[self.domain]["config"]
        for key in ("support_feedback","cartesian_feedback","landing_load","event_guidance","tempo","source_clearance"):
            if getattr(self.guide,key,False)!=config[key]:raise ValueError("Hybrid recipe changed: "+key)
        for key in ("refine_hand","refine_tail"):
            if getattr(self.guide,key,False)!=config.get(key,False):raise ValueError("Hybrid refinement recipe changed")
        if getattr(self.env.feedforward_provider,"__self__",None) is not self.guide:
            raise ValueError("Native hybrid controller owner changed")

    def reset(self):
        self._guard()
        if self.obs is not None or self.terminal:raise ValueError("A new episode needs a new owner/session, not a sparse-node reset")
        try:self.obs,info=self.env.reset()
        except BaseException:
            self._abort();raise
        w=self.library.witnesses[self.domain]
        profile=tuple(float(getattr(self.env.profile,k)) for k in CAPABILITIES)
        if (profile!=tuple(w["capabilities"]) or self.env.fixture_inputs["model_xml_sha256"]!=w["model_sha256"]
                or self.env.spec.timestep_s!=w["config"]["dt"] or self.env.mode!="route"
                or not self.env.interrupt_on_move or not info["source_summary"]["success"]):
            raise ValueError("Physical domain/source does not match option evidence")
        self.expected_time=float(self.env.data.time)
        if not math.isfinite(self.expected_time):self._abort();raise ValueError("Invalid admitted Native clock")
        self.ready=True;self._capture_boundary()
        return self.snapshot()

    def snapshot(self):
        if self.obs is None:raise ValueError("No admitted source")
        self._check_boundary()
        contacts=tuple(self.env.contact_intent[next(l for l in self.env.contact_intent if l.value==name)] for name in LIMBS)
        return GraphState(self.domain,contacts,self.env._move_index,self.ready,self.active is not None,self.terminal,self.token,
            {k:np.asarray(v).copy() for k,v in self.obs.items()})

    def execute(self,action,*,max_low_decisions=1000,low_policy=None):
        self._guard()
        if type(max_low_decisions) is not int or not 1<=max_low_decisions<=1500:raise ValueError("Bound Native option duration")
        state=self.snapshot();mask=self.library.mask(state)
        if type(action) is not int or not 0<=action<len(mask) or not mask[action]:raise ValueError("Unqualified option or unsafe WAIT")
        if self.active is None:
            w=self.library.witnesses[self.domain]
            option=next(o for o in w["options"] if o["index"]==state.cursor and self.library.action(o["limb"],o["target"])==action)
            live_goal=self.env.goal
            if (live_goal[0].value,live_goal[1])!=(LIMBS[option["limb"]],option["target"]):
                raise ValueError("This fixed-route Native owner cannot command the selected alternative")
            self.active=dict(option=option,policy=low_policy,start=self.expected_time,reward=0.,work_J=0.,low_decisions=0,handoff=None)
            self.ready=False
        elif low_policy is not None and low_policy is not self.active["policy"]:
            raise ValueError("Do not change a busy option's controller")
        active=self.active;option=active["option"];failure=False;complete=False;info={}
        for _ in range(max_low_decisions):
            try:
                action_value=self.guide.action(self.env) if active["policy"] is None else active["policy"](self.obs)
                self._guard()  # Policy/guide callbacks must not alter accepted control history.
                self.obs,reward,terminated,truncated,info=self.env.step(action_value)
            except BaseException:
                self._abort()
                raise  # No operational abort is relabeled as a physical transition.
            time_s=float(self.env.data.time);elapsed=time_s-self.expected_time
            if not math.isfinite(time_s) or not -1e-10<=elapsed<=.0200000001:
                self._abort();raise RuntimeError("Invalid actual Native decision clock")
            self.expected_time=time_s;active["low_decisions"]+=1;active["reward"]+=float(reward)
            self._capture_boundary()
            if truncated:
                self.terminal=True;self.active=None
                raise RuntimeError("Operational truncation is not a physical option failure")
            if not info.get("observation_valid") or not info.get("cost_measurement_valid"):
                self.terminal=True;self.active=None
                raise RuntimeError("Unavailable physical evidence; do not train an option transition")
            active["work_J"]+=info["measured_costs"]["work_absolute_J"]
            failure=bool(info["physical_failure"])
            handoff=next((e for e in info.get("events",()) if e.get("event")=="MOVE_READY" and e.get("move_index")==option["index"]),None)
            if handoff is not None:active["handoff"]=handoff
            complete=active["handoff"] is not None and active["handoff"]["target"]==option["target"] and self.env._move_index==option["index"]+1
            # The last MOVE_READY can precede the additional route-rise gate.
            if option["index"]==max(o["index"] for o in self.library.witnesses[self.domain]["options"]) and not terminated:complete=False
            complete &= not failure
            if complete or failure or terminated:break
        timeout=not complete and not failure and not self.env._done
        self.terminal=bool(failure or self.env._done)
        if complete:
            if self.snapshot().contacts!=tuple(option["destination"]):raise RuntimeError("Measured handoff contact node mismatch")
        target_error=None
        if complete:
            limb=option["limb"]
            target_error=float(np.linalg.norm(self.obs["end_effector_relative"][limb]-self.obs["contact_frames_relative"][limb,:3]))
        qualified_complete=complete and target_error<=.01
        self.ready=qualified_complete
        if complete and not qualified_complete:self._abort()
        qualified_controller=self.current_implementation_qualified and active["policy"] is None
        receipt=dict(abi=ABI,option_index=option["index"],limb=option["limb"],target=option["target"],source=option["source"],
            destination=self.snapshot().contacts,duration_s=self.expected_time-active["start"],native_reward=active["reward"],
            start_time_s=active["start"],end_time_s=self.expected_time,
            work_J=active["work_J"],low_decisions=active["low_decisions"],complete=complete,failure=failure,
            grounded_complete=qualified_complete,target_error_m=target_error,
            option_timeout=timeout,terminal=self.terminal,owner_token=self.token,reference_history_preserved=True,
            ppo_admissible=qualified_controller and math.isfinite(self.expected_time-active["start"])
                and self.expected_time>active["start"] and not timeout and (qualified_complete or failure),
            qualification="historical_native_impl" if qualified_controller else "changed_controller_or_learned_replacement_requires_qualification")
        if not timeout:self.active=None
        return self.snapshot(),receipt


def build_current_owner(library,domain,budget,*,mode="route"):
    """Future grant-bound construction. Does NOT reset/integrate on creation.

    Changed source is explicitly revalidation-only; a new evidence-bound library
    version is needed to admit its outcomes to HL PPO. No old account is opened.
    """
    if getattr(budget,"native_guard_installed",False) is not True:raise PermissionError("New physical authority and global Native meter required")
    if mode not in ("route","first_foot"):raise ValueError("Explicit supported Native task required")
    from unittest.mock import patch
    from . import motor_env
    from .motor_cases import case_fixture
    from .motor_skill import MotorSkillSpec
    from .motor_teacher import CommandGuide
    w=library.witnesses[domain];c=w["config"]
    with patch.object(motor_env,"make_natural_fixture",side_effect=lambda *a,**kw:case_fixture(c["profile"],c["world"],c["dt"])):
        env=motor_env.MotorEnv(budget=budget,spec=MotorSkillSpec(timestep_s=c["dt"],episode_s=c["episode_s"]),
            mode=mode,interrupt_on_move=True)
    if (tuple(float(getattr(env.profile,k)) for k in CAPABILITIES)!=tuple(w["capabilities"])
            or env.fixture_inputs["model_xml_sha256"]!=w["model_sha256"]):
        raise ValueError("Constructed domain differs from historical recipe, before any Native reset")
    import inspect
    parameters=inspect.signature(CommandGuide).parameters
    kwargs=dict(expected_sha256=c["guide_sha256"],expected_bundle=c["guide_files"],tempo=c["tempo"],
        support_feedback=c["support_feedback"],cartesian_feedback=c["cartesian_feedback"],landing_load=c["landing_load"],
        event_guidance=c["event_guidance"],refine_hand=c.get("refine_hand",False),refine_tail=c.get("refine_tail",False))
    for key in tuple(kwargs):
        if key not in parameters:
            if kwargs[key] is not False:raise ValueError("Pinned controller does not implement requested "+key)
            del kwargs[key]  # Historical BASE recipes predate opt-in refinement arguments.
    guide=CommandGuide(c["guide"],**kwargs)
    guide.source_clearance=c["source_clearance"];env.feedforward_provider=guide.feedforward
    root=Path(inspect.getfile(motor_env)).resolve().parents[2]
    actual={p:sha(root/p) for p in w["source_pins"] if p.startswith("src/boulder_v1/")}
    return env,guide,fingerprint(actual)


def prepare_current_hybrid(library,domain,budget):
    env,guide,identity=build_current_owner(library,domain,budget)
    return NativeHybridSession(library,domain,env,guide,budget,runtime_source_fingerprint=identity,allow_revalidation=True)
