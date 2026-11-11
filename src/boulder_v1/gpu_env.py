"""Device-resident MJX-Warp climbing, ABI boulder_gpu_motor_v3.

No host contact queries, inverse kinematics, reference planner, per-world Python
step, or force injection in the hot path. Native MuJoCo remains the oracle.
The new gravity-compensated impedance controller is NOT the historical teacher.
"""
from typing import NamedTuple

import jax
import jax.numpy as jp
import mujoco
from mujoco import mjx
import numpy as np

from boulder_v1.gpu_model import REST_FIXTURES, climbing_model
from boulder_v1.contact_geometry import canonical_geometry
from boulder_v1.mjcf_builder import END_EFFECTOR_SITES, get_grasp_equality_name
from boulder_v1.schema import Affordance, Limb
from boulder_v1.runtime import IMPEDANCE_GAINS
from boulder_v1.static_state import initialize_static_reference
from boulder_v1.static_control import assess_static_startup
from boulder_v1.foot_realism import shoe_plane_clearance

ABI = "boulder_gpu_motor_v3"
ROM_EPS = 2e-6  # Float32 quantization allowance, not native qualification.
FORCE_EPS = 1e-4


class State(NamedTuple):
    data: object
    obs: jax.Array
    reward: jax.Array
    done: jax.Array
    success: jax.Array
    failure: jax.Array
    elapsed: jax.Array  # Actual duration of THIS decision, not episode age.
    reference: jax.Array
    rate: jax.Array
    stamina: jax.Array
    assigned: jax.Array
    source: jax.Array
    goals: jax.Array
    moving: jax.Array
    separated: jax.Array
    support_ticks: jax.Array
    ready_ticks: jax.Array
    ready_previous: jax.Array
    ticks: jax.Array
    move: jax.Array
    previous_action: jax.Array
    filtered_acceleration: jax.Array
    work: jax.Array
    fatigue_updates: jax.Array
    release_ticks: jax.Array
    admitted: jax.Array
    forbidden: jax.Array
    skill_complete: jax.Array
    operational_abort: jax.Array
    support_fraction: jax.Array
    support_request: jax.Array
    separation_ticks: jax.Array
    stance: object = None  # Optional task-local, batched pytree; legacy states need no extra data.


class Measurements(NamedTuple):
    foot_force: jax.Array  # [world, foot, hold], only admissible real contacts.
    foot_slip: jax.Array
    contacts: jax.Array  # [world, limb, hold], all contacts, not just loaded.
    hand_load: jax.Array
    hand_rows: jax.Array
    hand_hold: jax.Array
    hand_active: jax.Array
    bad_contact: jax.Array
    overflow: jax.Array
    foot_utilization: jax.Array
    foot_patch: jax.Array  # Sole-local force centroid, toe/heel/medial/lateral fractions, availability.
    external_world: jax.Array  # Signed foot/hand forces ON actor, including hand collision/equality.
    foot_points: jax.Array  # Unweighted actual admissible contact means per foot/hold, as Native allocator.
    foot_point_count: jax.Array


def motor_reference(reference, rate, action, ranges, dt):
    """Batched discrete braking envelope; no ROM-boundary position teleport."""
    acceleration = 2. * dt
    def braking(distance):
        ticks = jp.maximum(1., jp.ceil((jp.sqrt(1. + 8. * distance / (acceleration * dt)) - 1.) / 2.))
        return (distance / dt + acceleration * ticks * (ticks - 1.) / 2.) / ticks
    lower = jp.maximum(jp.maximum(-.5, rate-acceleration), -braking(jp.maximum(0., reference-ranges[:, 0])))
    upper = jp.minimum(jp.minimum(.5, rate+acceleration), braking(jp.maximum(0., ranges[:, 1]-reference)))
    velocity = jp.clip(.5*action, jp.minimum(lower, upper), upper)
    wanted = reference + dt*velocity
    return wanted, velocity, jp.any(lower > upper+ROM_EPS, axis=-1)


def stamina_step(stamina, load, base_capacity, active, dt, fatigue=.01, recovery=.05):
    depleted = jp.maximum(0., stamina-fatigue*jp.square(load/base_capacity)*dt)
    recovered = 1.-(1.-stamina)*jp.exp(-recovery*dt)
    return jp.where(active, depleted, recovered)


def support_clock(previous, supporting, separated):
    """First admitted endpoint counts as one sample, hence zero elapsed time."""
    return jp.where(supporting & separated,previous+1,0)


def release_invalid_grips(eq_active,eq_hands,invalid_hands):
    """Break sampled invalid point grips, including on a terminal interval."""
    return eq_active & ~invalid_hands[:,eq_hands]


def capture_facing(site_rotation,target_rotation):
    """Native compatibility(-site Z, outward) compares against -outward."""
    a,b=site_rotation[..., :,2],target_rotation[..., :,2]
    cosine=jp.sum(a*b,axis=-1)/jp.maximum(jp.linalg.norm(a,axis=-1)*jp.linalg.norm(b,axis=-1),1e-12)
    return jp.clip(cosine,0.,1.)


def sphere_box_gap(center, rotation, size, sphere_center, radius):
    local = jp.einsum("...ji,...j->...i", rotation, sphere_center-center)
    q = jp.abs(local)-size
    return jp.linalg.norm(jp.maximum(q, 0.), axis=-1)+jp.minimum(jp.max(q, axis=-1), 0.)-radius


def box_gap(center, rotation, size, other_center, other_rotation, other_size):
    """15-axis SAT signed gap. Positive value conservatively bounds clearance.

    This is not Euclidean distance at edges/corners. Requiring >0.2mm is stricter
    than Euclidean >0.2mm there; contact absence is separately mandatory.
    """
    a, b = jp.swapaxes(rotation, -1, -2), jp.swapaxes(other_rotation, -1, -2)
    cross = jp.cross(a[..., :, None, :], b[..., None, :, :]).reshape(a.shape[:-2]+(9, 3))
    axes = jp.concatenate((a, b, cross), axis=-2)
    norm = jp.linalg.norm(axes, axis=-1)
    axes = axes/jp.maximum(norm[..., None], 1e-10)
    r1 = jp.sum(jp.abs(jp.einsum("...ki,...ij->...kj", axes, rotation))*size[..., None, :], axis=-1)
    r2 = jp.sum(jp.abs(jp.einsum("...ki,...ij->...kj", axes, other_rotation))*other_size[..., None, :], axis=-1)
    projected = jp.abs(jp.einsum("...ki,...i->...k", axes, other_center-center))-r1-r2
    return jp.max(jp.where(norm>1e-6, projected, -jp.inf), axis=-1)


class GpuClimbingEnv:
    action_size = 26
    dt = .002

    def __init__(self, nworld=16, profile="baseline", task="stance", backend="mjx-warp", decimation=10,
                 collision_mode="analytic_box",graph_mode="warp",warm_start=False,progress_reward=False,support_bank=False,lift_clearance=.002,lift_target_tolerance=0.,
                 *, fixture=None, source_qpos=None, factory=None):
        if fixture is not None and (type(fixture) is not str or fixture not in ("high_reach", *REST_FIXTURES)):
            raise ValueError("Unknown climbing fixture")
        if factory is not None and (not callable(factory) or profile != "baseline" or fixture != "symmetric_slope15"):
            raise ValueError("Custom factory requires the baseline symmetric_slope15 fixture")
        if source_qpos is not None and fixture not in REST_FIXTURES:
            raise ValueError("Source overrides are resting-only")
        if backend != "mjx-warp" or not 1 <= nworld <= 4096 or task not in ("stance", "liftoff", "transfer", "route", "command"):
            raise ValueError("Require MJX-Warp, a bounded batch, and a known task")
        if type(decimation) is not int or not 1 <= decimation <= 10:
            raise ValueError("decimation must be 1..10 native intervals")
        if (any(type(v) is not bool for v in (warm_start,progress_reward,support_bank))
                or lift_clearance not in (.002,.02) or lift_target_tolerance not in (0.,.01)
                or support_bank and task not in ("liftoff","transfer")):
            raise ValueError("Unknown explicit source/controller/qualification curriculum")
        if jax.default_backend() != "gpu":
            raise RuntimeError("GPU required; no silent CPU fallback")
        self.nworld, self.task, self.decimation = nworld, task, decimation
        self.progress_reward=progress_reward
        self.lift_clearance=lift_clearance
        self.lift_target_tolerance=lift_target_tolerance
        self.warm_seed=None
        self.decision_dt = self.dt*decimation
        if fixture in REST_FIXTURES:
            source_options = dict(fixture=fixture, source_qpos=source_qpos)
            if factory is not None:
                source_options["factory"] = factory
            self.native, admitted, scene, physical, self.identity = climbing_model(
                profile, **source_options)
        else:
            self.native, admitted, scene, physical, self.identity = climbing_model(profile)
        self.scene=scene
        m = self.native
        if ((m.nq,m.nv,m.nu)!=(32,31,25) or m.opt.cone!=mujoco.mjtCone.mjCONE_PYRAMIDAL
                or np.any(m.actuator_dyntype!=mujoco.mjtDyn.mjDYN_NONE)
                or np.any(m.eq_type!=mujoco.mjtEq.mjEQ_CONNECT)
                or not np.isin(m.geom_condim,(1,3)).all() or not np.isin(m.pair_dim,(1,3)).all()):
            raise ValueError("Unsupported physics ABI; never silently reinterpret actuators, equalities or contact rows")
        if collision_mode not in ("native","tight_ccd","analytic_box"):
            raise ValueError("Unknown GPU collision algorithm setting")
        gpu_model=mujoco.MjModel.from_xml_string(self.identity["xml"])
        if collision_mode=="tight_ccd": gpu_model.opt.ccd_tolerance=1e-8
        if collision_mode=="analytic_box": gpu_model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
        if graph_mode not in ("warp","staged"): raise ValueError("Unknown graph capture mode")
        from mujoco.mjx.warp.types import GraphMode
        self.model = mjx.put_model(gpu_model, impl="warp",graph_mode=(
            GraphMode.WARP_STAGED if graph_mode=="staged" else GraphMode.WARP))
        self.identity["gpu_option_overrides"]=dict(collision_mode=collision_mode,
            ccd_tolerance=float(gpu_model.opt.ccd_tolerance),disableflags=int(gpu_model.opt.disableflags),
            native_ccd_tolerance=float(m.opt.ccd_tolerance),native_disableflags=int(m.opt.disableflags))
        self.holds = tuple(r.id for r in scene.contact_regions)
        self.limbs = (Limb.LEFT_HAND, Limb.RIGHT_HAND, Limb.LEFT_FOOT, Limb.RIGHT_FOOT)
        self.hold_geoms = jp.asarray([m.geom("geom_"+h).id for h in self.holds])
        self.effectors = jp.asarray([m.site(END_EFFECTOR_SITES[l]).id for l in self.limbs])
        self.effector_geoms = jp.asarray([m.geom(l.value.lower()+"_geom").id for l in self.limbs])
        self.effector_bodies = jp.asarray(m.geom_bodyid[np.asarray(self.effector_geoms)])
        self.body_ids, self.body_roots = jp.asarray(m.geom_bodyid), jp.asarray(m.body_rootid)
        ancestors=np.zeros((m.nbody,m.nv),np.float32)
        for body in range(m.nbody):
            parent=body
            while parent:
                ancestors[body,m.dof_bodyid==parent]=1.
                parent=int(m.body_parentid[parent])
        self.dof_ancestors=jp.asarray(ancestors)
        self.sizes, self.geom_types = jp.asarray(m.geom_size), jp.asarray(m.geom_type)
        root_body=int(m.jnt_bodyid[0])
        self.root_body=root_body
        self.visible_actor=jp.asarray((m.body_rootid[m.geom_bodyid]==root_body)&(m.geom_rgba[:,3]>0))
        self.source_holds = jp.asarray([self.holds.index(scene.start_configuration[l]) for l in self.limbs])
        targets = ("left_reach_target", "reach_target", "foot_target", "right_foot_target")
        if all(h in self.holds for h in targets):
            self.target_holds = jp.asarray([self.holds.index(h) for h in targets])
        elif task == "stance":
            self.target_holds = self.source_holds
        else:
            raise ValueError("Moving tasks require all four real transfer targets")
        self.hold_sites = jp.asarray([[m.site(("site_step_" if l.is_foot and Affordance.STEP in r.affordances
            else "site_")+r.id).id for r in scene.contact_regions] for l in self.limbs])
        self.affordances = jp.asarray([[((Affordance.GRASP if l.is_hand else Affordance.STEP) in r.affordances)
            for r in scene.contact_regions] for l in self.limbs])
        self.quality = jp.asarray([r.grip_quality for r in scene.contact_regions])
        self.hold_friction=jp.asarray([r.friction for r in scene.contact_regions])
        self.foot_normals = jp.asarray([canonical_geometry(r).foot_surface_frame.normal for r in scene.contact_regions])
        self.foot_surface_positions=jp.asarray([canonical_geometry(r).foot_surface_frame.position for r in scene.contact_regions])
        if fixture in REST_FIXTURES:
            self.foot_surface_rotations = jp.asarray([
                canonical_geometry(r).foot_surface_frame.rotation for r in scene.contact_regions])
        equalities = np.full((2, len(self.holds)), -1, np.int32)
        for hand, limb in enumerate(self.limbs[:2]):
            for h, region in enumerate(scene.contact_regions):
                if Affordance.GRASP in region.affordances:
                    equalities[hand, h] = m.equality(get_grasp_equality_name(limb, region.id)).id
        self.eq_lookup = jp.asarray(equalities)
        self.eq_hands = jp.asarray([np.flatnonzero(equalities == i)[0]//len(self.holds) for i in range(m.neq)])
        self.eq_holds = jp.asarray([np.argwhere(equalities == i)[0, 1] for i in range(m.neq)])
        joints = m.actuator_trnid[:, 0]
        if not np.array_equal(m.jnt_qposadr[joints], np.arange(7,32)):
            raise ValueError("Motor ABI ordering changed")
        self.ranges = jp.asarray(m.jnt_range[joints], jp.float32)
        self.gear = jp.asarray(np.abs(m.actuator_gear[:, 0]), jp.float32)
        self.upper_mask=jp.asarray([any(s in m.joint(int(j)).name for s in ("shoulder","elbow","wrist")) for j in joints])
        gains = [IMPEDANCE_GAINS[m.joint(int(j)).name.split("_")[0]] if
            m.joint(int(j)).name.startswith("waist") else IMPEDANCE_GAINS[
                m.joint(int(j)).name.split("_")[1]] for j in joints]
        self.kp, self.kd = jp.asarray(gains).T
        self.profile = jp.asarray([v for k,v in physical.to_dict().items() if k not in ("name", "power_scale")])
        self.grip_capacity, self.fatigue, self.recovery = physical.grip_capacity, physical.grip_fatigue_rate, physical.grip_recovery_rate
        startup=self._source_startup(m,admitted,scene,physical)
        if not startup["admissible"]:
            raise ValueError("Offline source preload unresolved: "+startup["reason"])
        names=[m.joint(int(j)).name for j in joints]
        self.preload=jp.asarray([startup["feedforward_Nm"][name] for name in names],jp.float32)
        self.stance_feedforward=jp.asarray([startup["allocation"]["torques_Nm"][name] for name in names],jp.float32)
        self.unload_banks=None
        bank_plans={}
        if support_bank:
            from boulder_v1.motion_support import estimate_support_torques
            banks=[np.asarray(self.stance_feedforward).copy() for _ in range(4)]
            for index,limb in enumerate(self.limbs[2:],2):
                contacts={l:h for l,h in scene.start_configuration.items() if l!=limb}
                plan=estimate_support_torques(m,scene,physical,admitted.qpos.copy(),contacts,
                    allocation_mode="constrained",motor_reserve_fraction=.1)
                banks[index]=np.array([plan["torques_Nm"][name] for name in names])
                bank_plans[limb.value]={k:plan[k] for k in ("forces_world_N","root_balance_residual","scope")}
            self.unload_banks=jp.asarray(np.stack(banks),jp.float32)
        self.identity["source_preload_forward_solves"]=startup["native_forward_solves"]
        self.identity["source_preload_scope"]="One offline native instantaneous solve per model; no integration or settled-state adoption"
        single = mjx.make_data(gpu_model, impl="warp", naconmax=128*nworld, njmax=512)
        single = single.replace(qpos=jp.asarray(admitted.qpos, jp.float32), qvel=jp.asarray(admitted.qvel, jp.float32),
            eq_active=jp.asarray(admitted.eq_active))
        self.initial_data = jax.vmap(lambda _: single)(jp.arange(nworld))
        self.forward = jax.vmap(lambda d: mjx.forward(self.model, d))
        self.physics = jax.vmap(lambda d: mjx.step(self.model, d))
        self._initial_q = jp.asarray(admitted.qpos, jp.float32)
        self._initial_reference = jp.broadcast_to(self._initial_q[7:], (nworld,25))
        self.reset = jax.jit(self._reset)
        self.step = jax.jit(self._step)
        self.reset_done = jax.jit(self._reset_done)
        self.observation_size = 295+len(self.profile)+24*len(self.holds)
        h=len(self.holds); offset=0; self.observation_layout={}
        for name,size in (("qpos",32),("qvel",31),("reference",25),("rate",25),("previous_action",26),
                ("target_delta",12),("assigned",4*h),("goals",4*h),("moving",4),("phase",6),
                ("stamina",2),("hand_load",2),("capacity",2),("foot_force",2*h),("foot_slip",2*h),
                ("separated",4),("support_time",4),("readiness",1),("age",1),("profile",len(self.profile)),
                ("torque",25),("ranges",50),("forbidden",4*h),("contact_presence",4*h),("release_time",2),
                ("admitted",1),("skill_complete",1),("friction_utilization",2*h),("hold_friction",h),
                ("hold_quality",h),("hand_active",2),("hand_rows",2),("shoe_toe_and_sole_axes",12),
                ("sole_contact_patch",16),("COM_relative_to_shoes",6),("upper_squared_normalized_torque",1)):
            self.observation_layout[name]=[offset,offset+size]; offset+=size
        if offset!=self.observation_size: raise ValueError("Observation layout mismatch")
        self.contracts = dict(abi=ABI, model_xml_sha256=self.identity["model_xml_sha256"], profile=profile,
            hold_ids=list(self.holds), limb_order=[l.value for l in self.limbs], action_size=26,
            native_dt=self.dt, decimation=decimation, native_qualified=False,
            controller="bounded impedance plus fixed source motor-preload bank; no per-action historical planner",
            source="fresh native-capture-admitted seed, not settled or sparse checkpoint",
            rom_quantization_tolerance_rad=ROM_EPS, force_quantization_tolerance_N=FORCE_EPS,
            gpu_option_overrides=self.identity["gpu_option_overrides"],
            graph_mode=graph_mode,
            grip_lifecycle="sampled_invalid_grips_release_even_on_terminal_intervals_v2",
            capture_facing="Native_compatibility_minus_siteZ_against_minus_outward_v2",
            loading_clock="separation_gated_first_endpoint_zero_elapsed_v1",
            observation_layout=self.observation_layout,
            contact_style="actual_sole_local_force_centroid_and_overlapping_region_fractions_v1_not_anatomical_certification",
            effort_reward="negative_dt_times_0.03_upper_plus_0.01_all_squared_capacity_normalized_motor_torque_v1",
            foot_clearance="conservative 15-axis SAT plus both-epoch contact absence")
        self.contracts["progress_reward"]=progress_reward
        self.contracts["liftoff_qualification"]=dict(clearance_m=lift_clearance,sustained_s=.2,
            whole_shoe_vertical_clearance_required=lift_clearance>=.02,target_position_tolerance_m=lift_target_tolerance)
        if support_bank:
            self.contracts.update(controller="bounded impedance plus once-per-model Native-authored constrained three-contact MOTOR torque banks; unchanged real contact owner",
                support_bank_plans=bank_plans,unload_blend_s=2.,support_bank_scope="Source-posture bank, not per-state adaptive Native teacher; no root/contact force injection")
        if warm_start:
            # One actual device-integrated source preparation per model. Episode
            # resets reuse this physically reached seed, never a projected pose.
            initial=self._reset()._replace(goals=jp.broadcast_to(self.source_holds,(nworld,4)),moving=jp.full(nworld,-1,jp.int32))
            def warm(s):
                return jax.lax.scan(lambda s,_:(self._native(s,jp.zeros((nworld,26))),None),s,None,length=1010)[0]
            seed=jax.jit(warm)(initial);jax.block_until_ready(seed)
            if bool(jp.any((seed.done&~seed.success)|~seed.admitted|(seed.ready_ticks<250)|seed.operational_abort)):
                raise ValueError("Integrated GPU source warmup did not reach admission")
            self.warm_seed=seed
            self.contracts.update(source="actual_1010_interval_GPU_zero_reference_rate_preparation_then_seed_resets",
                GPU_source_preparation_intervals=nworld*1010)

    def _point_velocity(self, d, body, point, world):
        # mj_step leaves preintegration geometry/CDOF with endpoint qvel. Native
        # applied-contact sensors multiply that Jacobian by endpoint qvel, rather
        # than using the stale preintegration cvel cache.
        spatial=jp.einsum("bd,ndc,nd->nbc",self.dof_ancestors,d.cdof,d.qvel)[world,body]
        return spatial[...,3:]+jp.cross(spatial[...,:3], point-d.subtree_com[world, self.body_roots[body]])

    def _source_startup(self,model,data,scene,physical):
        reference,manager=initialize_static_reference(model,data,scene,physical,data.qpos.copy(),scene.start_configuration)
        return assess_static_startup(model,data,scene,physical,reference,manager)

    def measure(self, d, assigned, goals, moving):
        """Reduce the shared Warp contact pool once, not once per environment."""
        p, n = d._impl, self.nworld
        count = p.contact__geom.shape[0]
        contact_valid = jp.arange(count) < p.nacon.reshape(-1)[0]
        world = jp.clip(p.contact__worldid, 0, n-1)
        geom = jp.maximum(p.contact__geom, 0)
        address = p.contact__efc_address[:,0]
        valid = contact_valid & (address >= 0) & (address < p.nefc[world])
        row = jp.clip(address[:,None]+jp.arange(4), 0, p.efc__force.shape[1]-1)
        pyramid = p.efc__force[world[:,None], row]
        normal_force = jp.where(p.contact__dim == 1, pyramid[:,0], jp.sum(pyramid, axis=1))
        tangents = jp.stack((p.contact__friction[:,0]*(pyramid[:,0]-pyramid[:,1]),
            p.contact__friction[:,1]*(pyramid[:,2]-pyramid[:,3])),axis=1)
        tangents=jp.where((p.contact__dim==1)[:,None],0.,tangents)
        tangential_force = jp.where(p.contact__dim == 1, 0., jp.linalg.norm(tangents, axis=1))
        match = (geom[:,0,None] == self.effector_geoms) | (geom[:,1,None] == self.effector_geoms)
        other = jp.where(geom[:,0,None] == self.effector_geoms, geom[:,1,None], geom[:,0,None])
        surface = other[:,:,None] == self.hold_geoms
        contact_mask = contact_valid[:,None,None] & match[:,:,None] & surface
        contacts = jp.zeros((n,4,len(self.holds)), jp.int32).at[world].add(contact_mask.astype(jp.int32))
        allowed = (other == self.hold_geoms[assigned[world]]) | (
            (jp.arange(4)[None,:] == moving[world,None]) & (other == self.hold_geoms[goals[world]]))
        permitted = jp.any(match & allowed, axis=1)
        bad = valid & ((normal_force > FORCE_EPS) | (tangential_force > FORCE_EPS)) & ~permitted
        bad |= valid & ~jp.isin(p.contact__dim, jp.asarray([1,3]))
        bad |= valid & (~jp.isfinite(normal_force)|~jp.isfinite(tangential_force)|
            ~jp.all(jp.isfinite(p.contact__friction),axis=1)|~jp.all(jp.isfinite(p.contact__frame),axis=(1,2)))
        normal = jp.where((geom[:,1,None] == self.effector_geoms[2:])[...,None],
            p.contact__frame[:,None,0,:], -p.contact__frame[:,None,0,:])
        bodies = jp.broadcast_to(self.effector_bodies[2:], (count,2))
        points = jp.broadcast_to(p.contact__pos[:,None,:], (count,2,3))
        velocity = self._point_velocity(d,bodies,points,world[:,None])
        other_bodies = self.body_ids[other[:,2:]]
        velocity -= self._point_velocity(d,other_bodies,points,world[:,None])
        slip = jp.linalg.norm(velocity-normal*jp.sum(velocity*normal,axis=-1,keepdims=True),axis=-1)
        sole = d.geom_xmat[world[:,None],self.effector_geoms[None,2:],:,2]
        alignment = jp.einsum("cfi,hi->cfh",normal,self.foot_normals)
        mu = jp.min(p.contact__friction[:,:2],axis=-1)
        admissible = (jp.sum(sole*normal,axis=-1)[:,:,None] >= .9) & (alignment >= .9)
        admissible &= self.affordances[None,2:,:] & (normal_force[:,None,None] > 0)
        admissible &= (tangential_force <= mu*normal_force+FORCE_EPS)[:,None,None]
        foot_contacts = contact_mask[:,2:,:] & valid[:,None,None]
        forces = jp.zeros((n,2,len(self.holds))).at[world].add(
            jp.where(foot_contacts & admissible,normal_force[:,None,None],0.))
        point_mask=foot_contacts&admissible
        point_count=jp.zeros((n,2,len(self.holds))).at[world].add(point_mask.astype(jp.float32))
        point_sum=jp.zeros((n,2,len(self.holds),3)).at[world].add(jp.where(point_mask[...,None],p.contact__pos[:,None,None,:],0.))
        point_mean=point_sum/jp.maximum(point_count[...,None],1.)
        speeds = jp.zeros_like(forces).at[world].max(jp.where(
            foot_contacts & (normal_force>FORCE_EPS)[:,None,None],slip[:,:,None],0.))
        utilization=jp.zeros_like(forces).at[world].max(jp.where(foot_contacts &
            (normal_force>FORCE_EPS)[:,None,None],(tangential_force/jp.maximum(mu*normal_force,1e-12))[:,None,None],0.))
        bad |= jp.any(foot_contacts & ~admissible & (normal_force>FORCE_EPS)[:,None,None],axis=(1,2))
        bad |= valid & jp.any(match[:,2:] & ~jp.isfinite(slip),axis=1)
        bad_world = jp.zeros(n,jp.int32).at[world].max(bad.astype(jp.int32)) > 0
        # A box corner is not itself an edging label. Preserve force-weighted
        # regions and availability, without rewarding any requested shoe angle.
        rotation=d.geom_xmat[world[:,None],self.effector_geoms[None,2:]]
        local=jp.einsum("cfji,cfj->cfi",rotation,points-d.geom_xpos[world[:,None],self.effector_geoms[None,2:]])
        local=local/self.sizes[self.effector_geoms[None,2:]]
        weight=jp.where(jp.any(foot_contacts&admissible,axis=-1)&(local[...,2]<=-.8),normal_force[:,None],0.)
        medial=local[...,0]*jp.asarray([1.,-1.])
        bands=jp.stack((local[...,1]>=.6,local[...,1]<=-.6,medial>=.6,medial<=-.6),axis=-1)
        summed=jp.zeros((n,2,7)).at[world].add(weight[...,None]*jp.concatenate((local,bands.astype(jp.float32)),axis=-1))
        load=jp.zeros((n,2)).at[world].add(weight)
        patch=jp.concatenate((summed/jp.maximum(load[...,None],1e-12),(load>0.)[...,None]),axis=-1)
        rows = jp.arange(p.efc__force.shape[1])[None,:] < p.nefc[:,None]
        equality = rows & (p.efc__type == 0)
        eqid = jp.clip(p.efc__id,0,self.native.neq-1)
        hand_id = self.eq_hands[eqid]
        hand_mask = equality[:,:,None] & (hand_id[:,:,None] == jp.arange(2))
        loads = jp.sqrt(jp.sum(jp.where(hand_mask,jp.square(p.efc__force)[:,:,None],0.),axis=1))
        hand_rows = jp.sum(hand_mask,axis=1)
        hand_active = jp.sum(d.eq_active[:,:,None] & (self.eq_hands[:,None] == jp.arange(2)),axis=1)
        hand_hold = jp.max(jp.where(d.eq_active[:,:,None] & (self.eq_hands[:,None] == jp.arange(2)),
            self.eq_holds[None,:,None],-1),axis=1)
        wrench=normal_force[:,None]*p.contact__frame[:,0,:]+tangents[:,0,None]*p.contact__frame[:,1,:]+tangents[:,1,None]*p.contact__frame[:,2,:]
        external=self.body_roots[self.body_ids[geom[:,0]]]!=self.body_roots[self.body_ids[geom[:,1]]]
        sign=jp.where(geom[:,1,None]==self.effector_geoms,1.,-1.)
        vectors=jp.where((match&valid[:,None]&external[:,None])[...,None],sign[...,None]*wrench[:,None,:],0.)
        world_force=jp.zeros((n,4,3)).at[world].add(vectors)
        axes=jax.nn.one_hot(jp.maximum(jp.cumsum(equality,axis=1)-1,0)%3,3)
        hand_vectors=jp.einsum("nrh,nra,nr->nha",hand_mask.astype(jp.float32),axes,p.efc__force)
        world_force=world_force.at[:,:2].add(hand_vectors)
        overflow = jp.broadcast_to(jp.any(p.overflow != 0), (n,))
        return Measurements(forces,speeds,contacts,loads,hand_rows,hand_hold,hand_active,bad_world,overflow,utilization,patch,world_force,point_mean,point_count)

    def _gap(self,d,holds):
        a, b = self.effector_geoms[None,:], self.hold_geoms[holds]
        center, rotation, size = d.geom_xpos[:,a[0]],d.geom_xmat[:,a[0]],self.sizes[a]
        other_center, other_rotation = d.geom_xpos[jp.arange(self.nworld)[:,None],b],d.geom_xmat[jp.arange(self.nworld)[:,None],b]
        other_size = self.sizes[b]
        sphere = sphere_box_gap(center,rotation,size,other_center,other_size[...,0])
        boxes = box_gap(center,rotation,size,other_center,other_rotation,other_size)
        return jp.where(self.geom_types[b] == 2,sphere,boxes)

    def _observe(self,s,endpoint,measurement):
        n = self.nworld
        targets = endpoint.site_xpos[jp.arange(n)[:,None],self.hold_sites[jp.arange(4),s.goals]]
        if self.task=="liftoff":targets=targets.at[:,2,2].add(.02)
        positions = endpoint.site_xpos[:,self.effectors]
        phase = jp.where(~s.admitted,0,jp.where(s.moving < 0,5,jp.where(
            s.separated[jp.arange(n),jp.clip(s.moving,0,3)],3,1)))
        capacity = self.grip_capacity*self.quality[jp.maximum(measurement.hand_hold,0)]*s.stamina
        values = (endpoint.qpos,endpoint.qvel,s.reference,s.rate,s.previous_action,
            (targets-positions).reshape(n,-1),jax.nn.one_hot(s.assigned,len(self.holds)).reshape(n,-1),
            jax.nn.one_hot(s.goals,len(self.holds)).reshape(n,-1),jax.nn.one_hot(s.moving,4),
            jax.nn.one_hot(phase,6),s.stamina,measurement.hand_load/850.,capacity/850.,
            measurement.foot_force.reshape(n,-1)/800.,measurement.foot_slip.reshape(n,-1),
            s.separated.astype(jp.float32),jp.maximum(s.support_ticks-1,0).astype(jp.float32)*self.dt,
            s.ready_ticks[:,None].astype(jp.float32)*self.dt,s.ticks[:,None].astype(jp.float32)*self.dt,
            jp.broadcast_to(self.profile,(n,len(self.profile))),endpoint.qfrc_actuator[:,6:]/self.gear,
            jp.broadcast_to(self.ranges.reshape(-1),(n,50)),s.forbidden.reshape(n,-1).astype(jp.float32),
            (measurement.contacts>0).reshape(n,-1).astype(jp.float32),s.release_ticks.astype(jp.float32)*self.dt,
            s.admitted[:,None].astype(jp.float32),s.skill_complete[:,None].astype(jp.float32),
            measurement.foot_utilization.reshape(n,-1),jp.broadcast_to(self.hold_friction,(n,len(self.holds))),
            jp.broadcast_to(self.quality,(n,len(self.holds))),measurement.hand_active.astype(jp.float32),
            measurement.hand_rows.astype(jp.float32)/3.,
            endpoint.geom_xmat[:,self.effector_geoms[2:],:,1:].reshape(n,12),measurement.foot_patch.reshape(n,16),
            (endpoint.subtree_com[:,self.root_body,None,:]-endpoint.geom_xpos[:,self.effector_geoms[2:]]).reshape(n,6),
            jp.sum(jp.square(endpoint.qfrc_actuator[:,6:]/self.gear)*self.upper_mask,axis=-1,keepdims=True))
        return s._replace(obs=jp.concatenate(values,axis=1))

    def _empty(self):
        n=self.nworld
        z=jp.zeros(n); zi=jp.zeros(n,jp.int32); zb=jp.zeros(n,bool)
        assigned=jp.broadcast_to(self.source_holds,(n,4))
        goals=assigned if self.task in ("stance","command","liftoff") else assigned.at[:,2].set(self.target_holds[2])
        return State(self.initial_data,jp.zeros((n,self.observation_size)),z,zb,zb,zi,z,self._initial_reference,
            jp.zeros((n,25)),jp.ones((n,2)),assigned,assigned,goals,
            jp.full(n,-1 if self.task in ("stance","command") else 2,jp.int32),jp.zeros((n,4),bool),
            jp.zeros((n,4),jp.int32),zi,zb,zi,zi,jp.zeros((n,26)),jp.zeros((n,25)),z,zi,
            jp.zeros((n,2),jp.int32),zb,jp.zeros((n,4,len(self.holds)),bool),zb,zb,jp.ones(n),z,jp.zeros((n,4),jp.int32))

    def _reset(self):
        s=self._empty()
        if self.warm_seed is not None:
            seed=self.warm_seed
            s=s._replace(data=seed.data,reference=seed.reference,rate=seed.rate,stamina=seed.stamina,
                ticks=seed.ticks,ready_ticks=seed.ready_ticks,ready_previous=seed.ready_previous,admitted=seed.admitted)
        endpoint=self.forward(s.data)
        return self._observe(s,endpoint,self.measure(endpoint,s.assigned,s.goals,s.moving))

    def action_masks(self,s):
        occupied=jp.any(jax.nn.one_hot(s.assigned,len(self.holds),dtype=bool),axis=1)
        stable=(s.ready_ticks*self.dt >= .5) & (s.ticks >= 1000) & ~s.done & (s.moving<0)
        return stable[:,None,None] & self.affordances[None,:,:] & ~occupied[:,None,:] & ~s.forbidden

    def high_level_mask(self,s):
        """Flat limb*hold_count+hold actions, plus WAIT/continue; versioned ABI.

        Existing nine-hold/37-action checkpoints are intentionally incompatible.
        Eligibility is not a proof that an edge is physically executable.
        """
        return jp.concatenate((self.action_masks(s).reshape(self.nworld,-1),(~s.done)[:,None]),axis=1)

    def command_discrete(self,s,action):
        action=jp.broadcast_to(jp.asarray(action),(self.nworld,))
        if not jp.issubdtype(action.dtype,jp.integer):
            raise ValueError("High-level actions require integer indices")
        count=len(self.holds)
        next_state,accepted=self.command(s,action//count,action%count)
        waiting=(action==4*count)&~s.done
        return next_state,accepted|waiting

    def skill_snapshot(self,s):
        return dict(assigned=s.assigned,goal=s.goals,moving_limb=s.moving,
            equality_activation=s.data.eq_active,stamina=s.stamina,readiness_s=s.ready_ticks*self.dt,
            skill_complete=s.skill_complete,failure=s.failure,terminated=s.done,elapsed_s=s.elapsed,
            qpos=s.data.qpos,qvel=s.data.qvel)

    def command(self,s,limb,target):
        """High-level edge request. Mask is structural/readiness, not reachability proof."""
        limb=jp.broadcast_to(jp.asarray(limb,jp.int32),(self.nworld,))
        target=jp.broadcast_to(jp.asarray(target,jp.int32),(self.nworld,))
        valid=(limb>=0)&(limb<4)&(target>=0)&(target<len(self.holds))
        l,t=jp.clip(limb,0,3),jp.clip(target,0,len(self.holds)-1)
        valid &= self.action_masks(s)[jp.arange(self.nworld),l,t]
        goals=s.goals.at[jp.arange(self.nworld),l].set(jp.where(valid,t,s.goals[jp.arange(self.nworld),l]))
        selected=valid[:,None]&(jp.arange(4)[None,:]==l[:,None])
        return s._replace(goals=goals,moving=jp.where(valid,l,s.moving),
            source=jp.where(selected,s.assigned,s.source),separated=s.separated&~selected,
            support_ticks=jp.where(selected,0,s.support_ticks),skill_complete=jp.zeros_like(valid)),valid

    def motor_control(self,s,pre,measurement,ref,rate,action,admitted):
        blend=jp.clip(s.ticks*self.dt/.2,0.,1.);blend=blend*blend*(3.-2.*blend)
        feedforward=(1.-blend[:,None])*self.preload+blend[:,None]*self.stance_feedforward
        if self.unload_banks is not None:
            unload=jp.clip((s.ticks*self.dt-2.02)/2.,0.,1.)
            unload=unload*unload*(3.-2.*unload)*admitted*(s.moving>=2)
            feedforward=feedforward+unload[:,None]*(self.unload_banks[jp.clip(s.moving,0,3)]-self.stance_feedforward)
        control=jp.clip((self.kp*(ref-s.data.qpos[:,7:])+self.kd*(rate-s.data.qvel[:,6:])+feedforward)/self.gear,-1.,1.)
        return control,s.support_fraction,jp.ones(self.nworld,bool)

    def _reference_action(self, action):
        return action

    def _native(self,s,action):
        n=self.nworld; world=jp.arange(n); limbs=jp.arange(4)
        finite=jp.all(jp.isfinite(action),axis=1)
        action=jp.clip(jp.nan_to_num(action),-1.,1.)
        pre=self.forward(s.data)
        pre_m=self.measure(pre,s.assigned,s.goals,s.moving)
        ref,rate,infeasible=motor_reference(s.reference,s.rate,self._reference_action(action[:,:25]),self.ranges,self.dt)
        eq=s.data.eq_active
        admitted=s.admitted|((s.ticks>=1000)&(s.ready_ticks>=250))
        enabled=admitted&(s.moving>=0)
        control,support_fraction,controller_valid=self.motor_control(s,pre,pre_m,ref,rate,action,admitted)
        releasing=enabled&(s.moving<2)&(action[:,25]<-.5)
        eq=eq & ~(releasing[:,None] & (self.eq_hands[None,:] == s.moving[:,None]))
        candidate_eq=self.eq_lookup[jp.clip(s.moving,0,1),s.goals[world,jp.clip(s.moving,0,3)]]
        target_site=self.hold_sites[jp.arange(4),s.goals]
        source_site=pre.site_xpos[:,self.effectors]
        target_pos=pre.site_xpos[world[:,None],target_site]
        if self.task=="liftoff":target_pos=target_pos.at[:,2,2].add(.02)
        site_vel=self._point_velocity(pre,jp.broadcast_to(self.effector_bodies,(n,4)),source_site,world[:,None])
        gap=self._gap(pre,s.goals)
        orientation=capture_facing(pre.site_xmat[:,self.effectors],pre.site_xmat[world[:,None],target_site])
        capture_gate=(jp.linalg.norm(source_site-target_pos,axis=-1)<=.001)&(
            jp.linalg.norm(site_vel,axis=-1)<=.05)&(orientation>=np.cos(np.pi/6))
        capture_gate &= (gap<=.001)&(gap>-.001)&s.separated
        moving=jp.clip(s.moving,0,3)
        capturing=enabled&(s.moving<2)&(action[:,25]>.5)&capture_gate[world,moving]&(candidate_eq>=0)
        proposal=eq | (capturing[:,None] & (jp.arange(self.native.neq)[None,:] == candidate_eq[:,None]))
        def admit(_):
            scratch=self.forward(s.data.replace(ctrl=control,eq_active=proposal))
            measure=self.measure(scratch,s.assigned,s.goals,s.moving)
            capacity=self.grip_capacity*self.quality[jp.maximum(measure.hand_hold,0)]*s.stamina
            okay=jp.all((measure.hand_active<=1)&((measure.hand_active==0)|(
                (measure.hand_rows==3)&(measure.hand_load<=capacity))),axis=1)
            return jp.where((capturing&okay)[:,None],proposal,eq)
        eq=jax.lax.cond(jp.any(capturing),admit,lambda _:eq,operand=None)
        physics_input=jax.vmap(lambda frozen,new,old:new.where(frozen,old))(
            s.done,s.data.replace(ctrl=control,eq_active=eq),s.data)
        data=self._masked_physics(physics_input,s.done)
        applied=self.measure(data,s.assigned,s.goals,s.moving)
        capacity=self.grip_capacity*self.quality[jp.maximum(applied.hand_hold,0)]
        stamina=stamina_step(s.stamina,applied.hand_load,capacity,applied.hand_active>0,
            self.dt,self.fatigue,self.recovery)
        endpoint=self.forward(data)
        end=self.measure(endpoint,s.assigned,s.goals,s.moving)
        effective=self.grip_capacity*self.quality[jp.maximum(end.hand_hold,0)]*stamina
        assigned=s.assigned.at[:,:2].set(jp.where(end.hand_active>0,end.hand_hold,s.assigned[:,:2]))
        source_counts=applied.contacts[world[:,None],limbs,s.source]+end.contacts[world[:,None],limbs,s.source]
        source_gap=self._gap(endpoint,s.source)
        attached_source=jp.concatenate(((end.hand_active>0)&(end.hand_hold==s.source[:,:2]),jp.zeros((n,2),bool)),axis=1)
        separated_now=(source_counts==0)&(source_gap>.0002)&~attached_source
        separation_ticks=support_clock(s.separation_ticks,separated_now,jp.ones((n,4),bool))
        sep=s.separated|((limbs[None,:]==s.moving[:,None])&enabled[:,None]&separated_now)
        forbidden=s.forbidden|(sep[:,:,None]&jax.nn.one_hot(s.source,len(self.holds),dtype=bool))
        feet=end.foot_force[world[:,None],jp.arange(2),s.goals[:,2:]]>5.
        feet &= applied.foot_force[world[:,None],jp.arange(2),s.goals[:,2:]]>5.
        feet &= (end.foot_slip[world[:,None],jp.arange(2),s.goals[:,2:]]<=.01)&(
            applied.foot_slip[world[:,None],jp.arange(2),s.goals[:,2:]]<=.01)
        support_ticks=jp.concatenate((jp.zeros((n,2),jp.int32),
            support_clock(s.support_ticks[:,2:],feet,sep[:,2:])),axis=1)
        acquired=(support_ticks[:,2:]>=51)&sep[:,2:]
        assigned=assigned.at[:,2:].set(jp.where(acquired,s.goals[:,2:],assigned[:,2:]))
        feet_stance=(end.foot_force[world[:,None],jp.arange(2),assigned[:,2:]]>5.)&(
            applied.foot_force[world[:,None],jp.arange(2),assigned[:,2:]]>5.)
        qvel=endpoint.qvel
        handgap=self._gap(endpoint,assigned)[:,:2]
        hands_valid=(end.hand_active==1)&(end.hand_rows==3)&(end.hand_load<=effective)&(
            applied.hand_load<=effective)&(handgap<=.01)&(handgap>-.001)
        ready=jp.all(hands_valid,axis=1)&jp.all(feet_stance,axis=1)&~end.bad_contact&~applied.bad_contact
        ready &= (jp.linalg.norm(qvel[:,:3],axis=1)<=.02)&(jp.linalg.norm(qvel[:,3:6],axis=1)<=.05)&(
            jp.max(jp.abs(qvel[:,6:]),axis=1)<=.1)
        ready_ticks=jp.where(ready,jp.where(s.ready_previous,s.ready_ticks+1,0),0)
        selected_sep=sep[world,moving]
        hand_done=(s.moving<2)&(end.hand_active[world,jp.clip(s.moving,0,1)]==1)&(
            assigned[world,moving]==s.goals[world,moving])
        foot_done=(s.moving>=2)&(support_ticks[world,moving]>=1001)
        complete=enabled&selected_sep&(hand_done|foot_done)&(ready_ticks>=250)
        ticks=s.ticks+1
        stance_success=(s.moving<0)&(ticks>=1000)&(ready_ticks>=250)
        rise=endpoint.qpos[:,2]-self._initial_q[2]
        success=(stance_success & (self.task == "stance")) | (complete & (self.task == "transfer"))
        if self.task=="liftoff":
            clear=sep[:,2]&(source_counts[:,2]==0)&(source_gap[:,2]>self.lift_clearance)
            if self.lift_clearance>=.02:
                normal=self.foot_normals[s.source[:,2]];gid=self.effector_geoms[2]
                clearance=shoe_plane_clearance(endpoint.geom_xpos[:,gid],endpoint.geom_xmat[:,gid],self.sizes[gid],
                    self.foot_surface_positions[s.source[:,2]],normal,xp=jp)
                clear &= clearance>=self.lift_clearance
            if self.lift_target_tolerance:
                clear &= jp.linalg.norm(endpoint.site_xpos[:,self.effectors[2]]-target_pos[:,2],axis=-1)<=self.lift_target_tolerance
            support_ticks=support_ticks.at[:,2].set(support_clock(s.support_ticks[:,2],clear,jp.ones(n,bool)))
            success |= (support_ticks[:,2]>=101)&feet_stance[:,1]&jp.all(hands_valid,axis=1)&admitted
        success |= complete & (s.move==3) & (rise>=.08) & (self.task == "route")
        success |= (self.task == "command") & jp.all(assigned==self.target_holds,axis=1)&(rise>=.08)&(ready_ticks>=250)
        all_gaps=jax.vmap(lambda h:self._gap(endpoint,jp.full((n,4),h)),out_axes=2)(jp.arange(len(self.holds)))
        recontact=jp.any(s.forbidden & ((applied.contacts+end.contacts>0)|(all_gaps<=0.)),axis=(1,2))
        speed=(jp.linalg.norm(qvel[:,:3],axis=1)>.1)|(jp.linalg.norm(qvel[:,3:6],axis=1)>.5)|(
            jp.max(jp.abs(qvel[:,6:]),axis=1)>1.)
        rom=jp.any((endpoint.qpos[:,7:]<self.ranges[:,0]-ROM_EPS)|(
            endpoint.qpos[:,7:]>self.ranges[:,1]+ROM_EPS),axis=1)
        grip_bad=jp.any((end.hand_active>1)|((end.hand_active>0)&~hands_valid),axis=1)
        grip_bad |= jp.any((end.hand_active==0)&(jp.arange(2)[None,:]!=s.moving[:,None]),axis=1)
        release_ticks=jp.where((end.hand_active==0)&~sep[:,:2],s.release_ticks+1,0)
        grip_bad |= jp.any(release_ticks>250,axis=1)
        slip=jp.any(end.foot_slip>.01,axis=(1,2))|jp.any(applied.foot_slip>.01,axis=(1,2))
        finite &= jp.all(jp.isfinite(endpoint.qpos),axis=1)&jp.all(jp.isfinite(qvel),axis=1)
        actuation_bad=jp.any(jp.abs(data.qfrc_actuator[:,6:])>self.gear+FORCE_EPS,axis=1)
        actuation_bad |= jp.any(data.qfrc_actuator[:,:6]!=0.,axis=1)|jp.any(data.qfrc_applied!=0.,axis=1)|(
            jp.any(data.xfrc_applied!=0.,axis=(1,2)))
        actuation_bad |= jp.abs(jp.linalg.norm(endpoint.qpos[:,3:7],axis=1)-1.)>ROM_EPS
        # Exact support-radius test against the wall front plane, including
        # visible cosmetic geometry which may not participate in collisions.
        local_normal=endpoint.geom_xmat[:,:,1,:]
        shape=self.geom_types[None,:]; sizes=self.sizes[None,:,:]
        radius=jp.where(shape==6,jp.sum(jp.abs(local_normal)*sizes,axis=-1),
            jp.where(shape==4,jp.linalg.norm(local_normal*sizes,axis=-1),
                jp.where(shape==3,sizes[...,0]+sizes[...,1]*jp.abs(local_normal[...,2]),
                    jp.where(shape==5,sizes[...,0]*jp.linalg.norm(local_normal[...,:2],axis=-1)
                        +sizes[...,1]*jp.abs(local_normal[...,2]),sizes[...,0]))))
        wall=jp.any(self.visible_actor[None,:]&(-endpoint.geom_xpos[:,:,1]-radius < -ROM_EPS),axis=1)
        lost_foot=(s.ticks>=1000)&jp.any(~feet_stance&(
            jp.arange(2)[None,:]+2 != s.moving[:,None]),axis=1)
        # Physical gates do not stop the simulation before force/fatigue accounting.
        failures=(~finite,infeasible|rom,speed,grip_bad,end.bad_contact|applied.bad_contact,
            slip,recontact,jp.zeros(n,bool),ticks>=30000,wall|lost_foot,actuation_bad,~controller_valid)
        failure=jp.zeros(n,jp.int32)
        for code,bad in reversed(tuple(enumerate(failures,1))):
            failure=jp.where(bad,code,failure)
        success &= failure==0
        delta=endpoint.qpos[:,7:]-s.data.qpos[:,7:]
        work=jp.sum(jp.abs(data.qfrc_actuator[:,6:]*delta),axis=1)
        accel=(qvel[:,6:]-s.data.qvel[:,6:])/self.dt
        filtered=s.filtered_acceleration+jp.asarray(1.-np.exp(-self.dt/.05))*(accel-s.filtered_acceleration)
        target_distance=jp.linalg.norm(endpoint.site_xpos[:,self.effectors]-
            endpoint.site_xpos[world[:,None],self.hold_sites[limbs,s.goals]],axis=-1).mean(axis=1)
        prior_distance=jp.linalg.norm(pre.site_xpos[:,self.effectors]-
            pre.site_xpos[world[:,None],self.hold_sites[limbs,s.goals]],axis=-1).mean(axis=1)
        reward=.25*(prior_distance-.999**(self.dt/.02)*target_distance)-.05*self.dt-.001*work
        if self.progress_reward and self.task!="stance":
            target=jp.linalg.norm(endpoint.site_xpos[world,self.effectors[moving]]-target_pos[world,moving],axis=-1)
            prior=jp.linalg.norm(source_site[world,moving]-target_pos[world,moving],axis=-1)
            reward=5.*(prior-.999**(self.dt/.02)*target)-.05*self.dt-.001*work
        reward -= .001*jp.sum(jp.square(filtered),axis=1)*self.dt
        utilization_squared=jp.square(data.qfrc_actuator[:,6:]/self.gear)
        reward -= self.dt*(.03*jp.sum(utilization_squared*self.upper_mask,axis=1)+.01*jp.sum(utilization_squared,axis=1))
        reward -= jp.sum(jp.square(1.-stamina),axis=1)*self.dt
        reward += 5.*success-5.*(failure>0)+.1*complete
        reward += .25*jp.sum(sep&~s.separated,axis=1)
        reward += .5*jp.sum(acquired&(assigned[:,2:]!=s.assigned[:,2:]),axis=1)
        reward += .25*jp.sum((end.hand_active>0)&((pre_m.hand_active==0)|(
            pre_m.hand_hold!=end.hand_hold)),axis=1)
        reward += .1*self.dt*ready*(not self.progress_reward or self.task=="stance")
        reward -= .005*jp.sum(jp.square(action-s.previous_action),axis=1)
        operational=end.overflow|applied.overflow
        failure=jp.where(operational,0,failure)
        success &= ~operational
        reward=jp.where(operational,0.,reward)
        moving_next=s.moving; goals=s.goals; move=s.move
        if self.task == "route":
            move=jp.where(complete,jp.minimum(s.move+1,3),s.move)
            next_limb=jp.asarray([2,1,3,0])[move]
            moving_next=jp.where(complete,next_limb,s.moving)
            goals=goals.at[world,next_limb].set(jp.where(complete,self.target_holds[next_limb],goals[world,next_limb]))
        elif self.task == "command":
            moving_next=jp.where(complete,-1,s.moving)
            move=s.move+complete.astype(jp.int32)
        next_state=s._replace(data=data,reward=reward,done=(failure>0)|success|operational,success=success,failure=failure,
            elapsed=jp.full(n,self.dt),reference=ref,rate=rate,stamina=stamina,assigned=assigned,goals=goals,
            moving=moving_next,separated=sep,support_ticks=support_ticks,ready_ticks=ready_ticks,
            ready_previous=ready,ticks=ticks,move=move,previous_action=action,filtered_acceleration=filtered,
            work=s.work+work,fatigue_updates=s.fatigue_updates+1,release_ticks=release_ticks,admitted=admitted,
            forbidden=forbidden,skill_complete=complete,operational_abort=operational,support_fraction=support_fraction,
            support_request=jp.where(s.moving>=2,action[:,-1],0.),separation_ticks=separation_ticks)
        next_state=self._native_transition(s,next_state,pre,applied,endpoint,end)
        invalid_held=(end.hand_active>0)&~hands_valid
        data=next_state.data.replace(eq_active=release_invalid_grips(next_state.data.eq_active,self.eq_hands,invalid_held))
        # Preserve both interval measurements for task hooks before grip release.
        def released_observation(d):
            fresh=self.forward(d)
            return fresh,self.measure(fresh,assigned,goals,moving_next)
        endpoint,end=jax.lax.cond(jp.any(invalid_held),released_observation,lambda d:(endpoint,end),data)
        next_state=next_state._replace(data=data)
        return self._observe(next_state,endpoint,end)

    def _native_transition(self,previous,current,pre,applied,endpoint,end):
        """Task hook before decision-level terminal freezing; default is identity."""
        return current

    def _masked_physics(self,data,frozen):
        # Restore per-world integration leaves before any endpoint forward pass.
        # Shared Warp pools are scratch, not independently selectable worlds.
        advanced=self.physics(data)
        return jax.vmap(lambda mask,old,new:new.where(mask,old))(frozen,data,advanced)

    def _select(self,mask,original,replacement):
        # Data.where must run inside vmap: Warp contact pools are shared, not
        # ordinary per-world tree leaves. They are rebuilt before the next read.
        data=jax.vmap(lambda done,a,b:a.where(done,b))(mask,original.data,replacement.data)
        fields={name:jax.tree.map(lambda a,b:jp.where(
            mask.reshape((self.nworld,)+(1,)*(a.ndim-1)),b,a),getattr(original,name),getattr(replacement,name))
            for name in State._fields if name!="data"}
        return original._replace(data=data,**fields)

    def _reset_done(self,s):
        reset=s.done&~s.operational_abort
        return jax.lax.cond(jp.any(reset),lambda _:self._select(reset,s,self._reset()),lambda _:s,None)

    def _step(self,s,action):
        start_move=s.move
        def interval(carry,_):
            current,total_reward,duration=carry
            frozen=current.done|(current.move!=start_move)
            candidate=jax.lax.cond(jp.any(~frozen),lambda _:self._native(current._replace(done=frozen),action),lambda _:current,operand=None)
            selected=self._select(frozen,candidate,current)
            return (selected,total_reward+jp.where(frozen,0.,candidate.reward),
                duration+jp.where(frozen,0.,self.dt)),None
        (state,reward,duration),_=jax.lax.scan(interval,(s,jp.zeros(self.nworld),jp.zeros(self.nworld)),None,
            length=self.decimation)
        return state._replace(reward=reward,elapsed=duration)
