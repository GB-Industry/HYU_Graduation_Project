from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from .contact import GripController, GripDecision, can_attach as pure_can_attach
from .mjcf_builder import END_EFFECTOR_SITES, get_grasp_equality_name
from .runtime import _import_mujoco, compute_pose_control
from .schema import Affordance, BoulderScene, ClimberProfile, ContactRegion, Limb, Vec3

# Verified deterministic static four-point climbing stance for 25-DoF humanoid (v1.5.1):
# Root (pelvis): x=0.0000, y=-0.4609, z=1.2403, quat=[0.9832, 0.1822, -0.0105, 0.0066]
# Left hand matches H3 (-0.38, -0.02, 1.48)
# Right hand matches H4 (0.35, -0.02, 1.55)
# Left foot rests on H1 (-0.33, -0.05, 0.775)
# Right foot rests on H2 (0.33, -0.05, 0.775)
STATIC_STANCE_QPOS: tuple[float, ...] = (
    -0.0134, -0.6419, 1.2631, 0.9973, -0.0729, -0.006, 0.0002,
    -0.0061, -0.2482, -0.0156,
    1.1248, 0.3217, 0.0009, 0.9919, -0.0036,
    1.1731, -0.3564, 0.0021, 1.0684, -0.0028,
    1.768, 0.3104, -0.0244, 1.3863, -0.2831, 0.0012,
    1.7445, -0.3282, 0.0322, 1.3526, -0.2899, -0.0021,
)

STATIC_STANCE_TARGETS: dict[str, float] = {
    "waist_yaw": -0.0061,
    "waist_pitch": -0.2482,
    "waist_roll": -0.0156,
    "left_shoulder_pitch": 1.1248,
    "left_shoulder_roll": 0.3217,
    "left_shoulder_yaw": 0.0009,
    "left_elbow": 0.9919,
    "left_wrist": -0.0036,
    "right_shoulder_pitch": 1.1731,
    "right_shoulder_roll": -0.3564,
    "right_shoulder_yaw": 0.0021,
    "right_elbow": 1.0684,
    "right_wrist": -0.0028,
    "left_hip_pitch": 1.768,
    "left_hip_roll": 0.3104,
    "left_hip_yaw": -0.0244,
    "left_knee": 1.3863,
    "left_ankle_pitch": -0.2831,
    "left_ankle_roll": 0.0012,
    "right_hip_pitch": 1.7445,
    "right_hip_roll": -0.3282,
    "right_hip_yaw": 0.0322,
    "right_knee": 1.3526,
    "right_ankle_pitch": -0.2899,
    "right_ankle_roll": -0.0021,
}


@dataclass(frozen=True)
class GraspAttachment:
    limb: Limb
    region: ContactRegion
    eq_id: int
    eq_name: str


class AttachmentStateError(RuntimeError):
    """The live equality state and its attachment owner disagree."""


class GraspManager:
    """Owns the predeclared hand/foot attachments in one live MuJoCo episode.

    Backed by predeclared MuJoCo connect equality constraints.
    Supports runtime activation/deactivation without model recompilation.
    Integrates physical load measurement with GripController for breakable grips.
    """

    def __init__(self, model: Any, data: Any, scene: BoulderScene):
        self.model = model
        self.data = data
        self.scene = scene
        self.grip_controller = GripController()
        self._attachments: dict[Limb, GraspAttachment] = {}
        self._mujoco = _import_mujoco()
        self.initialized = False
        self._constraints: dict[int, GraspAttachment] = {}
        for region in scene.contact_regions:
            for limb in Limb:
                affordance = Affordance.GRASP if limb.is_hand else Affordance.STEP
                if affordance not in region.affordances:
                    continue
                name = get_grasp_equality_name(limb, region.id)
                eq_id = self._mujoco.mj_name2id(model, self._mujoco.mjtObj.mjOBJ_EQUALITY, name)
                if eq_id < 0:
                    continue
                att = GraspAttachment(limb, region, eq_id, name)
                self._validate_constraint(att)
                self._constraints[eq_id] = att

    def _validate_constraint(self, att: GraspAttachment) -> None:
        target = ("site_" if att.limb.is_hand else "site_step_") + att.region.id
        site1 = self.model.site(END_EFFECTOR_SITES[att.limb]).id
        site2 = self.model.site(target).id
        eq_id = att.eq_id
        if (self.model.equality(eq_id).name != att.eq_name
                or self.model.eq_type[eq_id] != self._mujoco.mjtEq.mjEQ_CONNECT
                or self.model.eq_objtype[eq_id] != self._mujoco.mjtObj.mjOBJ_SITE
                or self.model.eq_obj1id[eq_id] != site1 or self.model.eq_obj2id[eq_id] != site2):
            raise AttachmentStateError(f"Attachment equality {att.eq_name!r} has incorrect type or sites")

    def _read_live_attachments(self) -> dict[Limb, GraspAttachment]:
        active: dict[Limb, GraspAttachment] = {}
        for eq_id in range(self.model.neq):
            if not self.data.eq_active[eq_id]:
                continue
            att = self._constraints.get(eq_id)
            if att is None:
                name = self.model.equality(eq_id).name
                if name.startswith("grasp_"):
                    raise AttachmentStateError(f"Unregistered active attachment equality {name!r}")
                continue
            if att.limb in active:
                raise AttachmentStateError(f"Multiple active attachment equalities for {att.limb.value}")
            self._validate_constraint(att)
            active[att.limb] = att
        return active

    def active_attachments(self) -> dict[Limb, GraspAttachment]:
        """Derive live identities and reject registry drift without mutating state."""
        active = self._read_live_attachments()
        if active != self._attachments:
            raise AttachmentStateError("Attachment registry disagrees with live eq_active; explicitly initialize or synchronize")
        return active

    def contact_configuration(self) -> dict[Limb, str]:
        """Actual equality attachments, not desired holds or collision contacts."""
        return {limb: att.region.id for limb, att in self.active_attachments().items()}

    def registered_attachment(self, limb: Limb, region: ContactRegion) -> GraspAttachment:
        """Validate even an inactive target before the executor mutates its source."""
        name = get_grasp_equality_name(limb, region.id)
        eq_id = self._mujoco.mj_name2id(self.model, self._mujoco.mjtObj.mjOBJ_EQUALITY, name)
        att = self._constraints.get(eq_id)
        if att is None or att.region != region:
            raise AttachmentStateError(f"Attachment {name!r} does not match the registered scene")
        self._validate_constraint(att)
        return att

    def synchronize_from_live(self) -> None:
        """Explicitly adopt an existing, unambiguous live attachment state."""
        active = self._read_live_attachments()
        self._attachments = active
        self.initialized = True

    def require_session(self, model: Any, data: Any, scene: BoulderScene) -> None:
        if self.model is not model or self.data is not data or self.scene is not scene:
            raise AttachmentStateError("Manager is bound to a different model, data, or scene")
        if not self.initialized:
            raise AttachmentStateError("Episode is not initialized; call initialize_episode or synchronize_from_live")
        self.active_attachments()

    def _get_site_pos_and_normal(self, limb: Limb) -> tuple[Vec3, Vec3]:
        site_name = END_EFFECTOR_SITES[limb]
        site_data = self.data.site(site_name)
        pos = (float(site_data.xpos[0]), float(site_data.xpos[1]), float(site_data.xpos[2]))
        xmat = site_data.xmat.reshape((3, 3))
        if limb.is_hand:
            # Arm reaches along local -Z towards hand site
            normal = (-float(xmat[0, 2]), -float(xmat[1, 2]), -float(xmat[2, 2]))
        else:
            # Foot toe points along local +Y towards wall
            normal = (float(xmat[0, 1]), float(xmat[1, 1]), float(xmat[2, 1]))
        return pos, normal

    def can_attach(
        self,
        limb: Limb,
        region: ContactRegion,
        max_distance: float = 0.15,
        min_orientation: float = 0.2,
    ) -> bool:
        """Check whether limb end-effector is currently eligible to attach to region."""
        affordance = Affordance.GRASP if limb.is_hand else Affordance.STEP
        if affordance not in region.affordances:
            return False
        pos, normal = self._get_site_pos_and_normal(limb)
        target_pos = (region.position[0], region.position[1] - 0.04, region.position[2] + 0.098) if limb.is_foot else region.position
        return pure_can_attach(
            limb=limb,
            region=region,
            effector_pos=pos,
            effector_normal=normal,
            affordance=affordance,
            max_distance=max_distance,
            min_orientation=min_orientation,
            target_pos=target_pos,
        )

    def attach(self, limb: Limb, region: ContactRegion, force: bool = False) -> bool:
        """Attach limb to contact region via predeclared connect equality constraint."""
        self.active_attachments()
        affordance = Affordance.GRASP if limb.is_hand else Affordance.STEP
        if affordance not in region.affordances:
            raise ValueError(f"Limb {limb} cannot form an attachment on {region.id} with affordance {affordance}")
        if not force and not self.can_attach(limb, region):
            return False

        eq_name = get_grasp_equality_name(limb, region.id)
        eq_id = self._mujoco.mj_name2id(self.model, self._mujoco.mjtObj.mjOBJ_EQUALITY, eq_name)
        if eq_id < 0:
            raise KeyError(f"Equality constraint '{eq_name}' not found in compiled model")
        att = self.registered_attachment(limb, region)

        if limb in self._attachments:
            self.detach(limb)

        self.data.eq_active[att.eq_id] = True
        self._attachments[limb] = att
        return True

    def detach(self, limb: Limb) -> bool:
        """Detach limb from its current hold."""
        self.active_attachments()
        if limb not in self._attachments:
            return False
        att = self._attachments.pop(limb)
        self.data.eq_active[att.eq_id] = False
        return True

    def detach_all(self) -> None:
        """Detach all currently attached limbs."""
        self.active_attachments()
        for limb in list(self._attachments.keys()):
            self.detach(limb)

    def is_attached(self, limb: Limb) -> bool:
        """Return True if limb is currently attached to a hold."""
        return limb in self.active_attachments()

    def active_attachment(self, limb: Limb) -> ContactRegion | None:
        """Return ContactRegion attached to limb, or None if unattached."""
        att = self.active_attachments().get(limb)
        return att.region if att is not None else None

    def get_grasp_load(self, limb: Limb) -> float:
        """Measure the scalar magnitude of constraint reaction force on an active grasp (in Newtons).

        Extracts the 3D reaction force vector [fx, fy, fz] from data.efc_force for the
        limb's active equality constraint and computes its Euclidean norm: ||f|| = sqrt(fx^2 + fy^2 + fz^2).
        """
        att = self.active_attachments().get(limb)
        if att is None:
            return 0.0

        eq_id = att.eq_id
        # Rows in efc_force belonging to this equality constraint
        eq_rows = [
            i
            for i in range(self.data.nefc)
            if self.data.efc_type[i] == self._mujoco.mjtConstraint.mjCNSTR_EQUALITY
            and self.data.efc_id[i] == eq_id
        ]
        if not eq_rows:
            return 0.0

        forces = self.data.efc_force[eq_rows]
        return float(math.sqrt(sum(float(f) * float(f) for f in forces)))

    def evaluate_and_update(self, profile: ClimberProfile) -> dict[Limb, GripDecision]:
        """Evaluate active grasp loads against profile grip capacity; break attachments if overloaded."""
        self.active_attachments()
        decisions: dict[Limb, GripDecision] = {}
        for limb in list(self._attachments.keys()):
            att = self._attachments[limb]
            load = self.get_grasp_load(limb)
            _, normal = self._get_site_pos_and_normal(limb)
            decision = self.grip_controller.evaluate(
                profile=profile,
                region=att.region,
                hand_normal=normal,
                required_load=load,
            )
            decisions[limb] = decision
            if not decision.maintain:
                self.detach(limb)
        return decisions


def initialize_episode(
    model: Any,
    data: Any,
    scene: BoulderScene,
    profile: ClimberProfile | None = None,
    manager: GraspManager | None = None,
    attach_feet: bool = False,
) -> GraspManager:
    """Explicitly reset an episode to the existing demo stance and attachments.

    This operation is not a physical feasibility validation. Transition executors
    never call it. Resetting clears all old equality activations and solver state.
    """
    mujoco = _import_mujoco()
    gm = manager if manager is not None else GraspManager(model, data, scene)
    if gm.model is not model or gm.data is not data or gm.scene is not scene:
        raise AttachmentStateError("Cannot initialize a manager bound to a different session")
    initial = {limb: scene.region(hold) for limb, hold in scene.start_configuration.items()
               if limb.is_hand or attach_feet}
    for limb, region in initial.items():
        name = get_grasp_equality_name(limb, region.id)
        if not any(att.eq_name == name for att in gm._constraints.values()):
            raise AttachmentStateError(f"Initial attachment {name!r} is not registered")

    mujoco.mj_resetData(model, data)
    data.eq_active[:] = False
    gm._attachments.clear()
    gm.initialized = False
    data.qpos[: len(STATIC_STANCE_QPOS)] = STATIC_STANCE_QPOS
    if profile is not None:
        # Adapt root based on reach deltas relative to base profile (arm=0.58m, leg=0.82m)
        delta_arm = profile.arm_reach - 0.58
        delta_leg = profile.leg_reach - 0.82
        data.qpos[1] -= delta_arm * 0.70
        data.qpos[2] += delta_leg * 0.85
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    for limb, region in initial.items():
        gm.attach(limb, region, force=True)
    mujoco.mj_forward(model, data)
    gm.initialized = True
    gm.active_attachments()
    return gm


def setup_static_stance(
    model: Any,
    data: Any,
    scene: BoulderScene,
    profile: ClimberProfile | None = None,
    manager: GraspManager | None = None,
    attach_feet: bool = False,
) -> GraspManager:
    """Existing explicit initialization entry point; resets the whole episode."""
    return initialize_episode(model, data, scene, profile, manager, attach_feet)


@dataclass(frozen=True)
class StanceResult:
    steps: int
    time: float
    finite: bool
    supported: bool
    left_hand_attached: bool
    right_hand_attached: bool
    left_hand_load: float
    right_hand_load: float
    min_root_z: float
    final_root_z: float


def simulate_static_stance(
    model: Any,
    data: Any,
    scene: BoulderScene,
    profile: ClimberProfile,
    steps: int = 500,
    check_grip: bool = False,
    settle_steps: int = 30,
    kp: float = 5.0,
    kd: float = 0.5,
    manager: GraspManager | None = None,
) -> StanceResult:
    """Simulate the static four-point stance under full gravity with a free root (NO root stabilization)."""
    mujoco = _import_mujoco()
    manager = manager if manager is not None else initialize_episode(model, data, scene, profile=profile)
    manager.require_session(model, data, scene)

    min_root_z = float(data.qpos[2])

    for step_idx in range(steps):
        # Joint hold controller holding the static stance angles against gravity
        compute_pose_control(model, data, target_pose=STATIC_STANCE_TARGETS, kp=kp, kd=kd)
        mujoco.mj_step(model, data)

        curr_z = float(data.qpos[2])
        if curr_z < min_root_z:
            min_root_z = curr_z

        if check_grip and step_idx >= settle_steps:
            manager.evaluate_and_update(profile)

    values = list(data.qpos) + list(data.qvel)
    finite = all(math.isfinite(float(v)) for v in values)
    supported = float(data.qpos[2]) > 0.8  # Remained supported on wall above 0.8m (did not fall to floor)

    return StanceResult(
        steps=steps,
        time=float(data.time),
        finite=finite,
        supported=supported,
        left_hand_attached=manager.is_attached(Limb.LEFT_HAND),
        right_hand_attached=manager.is_attached(Limb.RIGHT_HAND),
        left_hand_load=manager.get_grasp_load(Limb.LEFT_HAND),
        right_hand_load=manager.get_grasp_load(Limb.RIGHT_HAND),
        min_root_z=min_root_z,
        final_root_z=float(data.qpos[2]),
    )
