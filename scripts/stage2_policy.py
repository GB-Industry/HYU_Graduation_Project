"""Frozen Stage2 actor export and engine-free Native observation/inference.

Only export() imports JAX/learning, after the supervised producer proof. Nothing
here advances physics, queries forces, updates statistics, or trains a learner.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np


CONTROLLER = "boulder_gpu_weight_shift_goal_conditioned_pressure_center_v7"
OBSERVATION = "boulder_gpu_weight_shift_observation_v1"
ACTION = "boulder_gpu_weight_shift_motor_v1:reference_rates"
SCHEMA = "stage2_portable_actor_v1"
LIMBS = ("LEFT_HAND", "RIGHT_HAND", "LEFT_FOOT", "RIGHT_FOOT")
HOLDS = ("left_hand", "left_foot", "right_hand", "right_foot")
BASELINE = dict(name="baseline", torso_length=.55, shoulder_width=.42, hip_width=.30,
    upper_arm_length=.31, forearm_length=.27, thigh_length=.42, shin_length=.40,
    mass_scale=1., rom_scale=1., strength_scale=1., power_scale=1., grip_capacity=850.,
    grip_fatigue_rate=.01, grip_recovery_rate=.05)
ARRAY_SHAPES = dict(hidden0_w=(635, 128), hidden0_b=(128,), hidden1_w=(128, 128),
    hidden1_b=(128,), actor_w=(128, 26), actor_b=(26,), stats_count=(),
    stats_mean=(635,), stats_m2=(635,), actor_mean_bound=())
OBSERVATION_BLOCKS = (("qpos", 32), ("qvel", 31), ("reference", 25), ("rate", 25),
    ("previous_action", 26), ("target_delta", 12), ("assigned", 16), ("goals", 16),
    ("moving", 4), ("phase", 6), ("stamina", 2), ("hand_load", 2), ("capacity", 2),
    ("foot_force", 8), ("foot_slip", 8), ("separated", 4), ("support_time", 4),
    ("readiness", 1), ("age", 1), ("profile", 13), ("torque", 25), ("ranges", 50),
    ("forbidden", 16), ("contact_presence", 16), ("release_time", 2), ("admitted", 1),
    ("skill_complete", 1), ("friction_utilization", 8), ("hold_friction", 4),
    ("hold_quality", 4), ("hand_active", 2), ("hand_rows", 2), ("shoe_toe_and_sole_axes", 12),
    ("sole_contact_patch", 16), ("COM_relative_to_shoes", 6), ("upper_squared_normalized_torque", 1),
    ("stance_original_motor_reference", 25), ("stance_cached_feedforward", 25),
    ("stance_horizon_remaining", 1), ("stance_perturb_active", 1), ("resting_goal_context", 3),
    ("weight_shift_geometry_goal", 86), ("weight_shift_commands", 3), ("weight_shift_raw_action", 3),
    ("weight_shift_mapper_reference", 25), ("weight_shift_mapper_virtual_root", 3),
    ("weight_shift_mapper_status", 2), ("weight_shift_cached_low_high", 50), ("weight_shift_cache_status", 4))


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def array_shapes(observation_size=635):
    if observation_size not in (635, 671):
        raise ValueError("Unsupported portable observation size")
    return dict(ARRAY_SHAPES, hidden0_w=(observation_size, 128),
        stats_mean=(observation_size,), stats_m2=(observation_size,))


def _arrays(values, observation_size=635):
    shapes = array_shapes(observation_size)
    if set(values) != set(shapes):
        raise ValueError("Portable actor array inventory mismatch")
    arrays = {}
    for name, shape in shapes.items():
        value = np.asarray(values[name])
        if value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError("Invalid float32 portable actor array: " + name)
        arrays[name] = value.copy()
    if (arrays["stats_count"] < 0 or np.any(arrays["stats_m2"] < 0)
            or arrays["actor_mean_bound"] != 2.):
        raise ValueError("Invalid frozen normalization/actor bound")
    return arrays


def _contracts(manifest, bank, worker):
    """Validate the family without reading any historical account or ledger."""
    contracts, cfg = manifest["contracts"], manifest["config"]
    env, model = contracts["environment"], contracts["model_abi"]
    controller = env["controller"]
    curriculum = manifest["curriculum"]
    api = worker._curriculum()
    rules = api.contract()
    layout = bank["layout"]
    api.assert_layout_split([layout, *curriculum["qualified_layouts"]])
    p = layout["parameters"]
    base = api._layout_scene(layout["scene"], [1/p[0], 1/p[1], -p[2], -p[3], -p[4]])
    registered = [api.layout_candidate(base, r["id"]) for r in rules["candidate_regions"]]
    trained = curriculum["trained_geometry_ids"]
    qualified = {l["geometry_id"]: l for l in curriculum["qualified_layouts"]}
    offset, observation_layout = 0, {}
    for name, size in OBSERVATION_BLOCKS:
        observation_layout[name] = [offset, offset+size]
        offset += size
    if (manifest.get("schema") != "boulder_gpu_learner_v1"
            or manifest.get("dynamics_state_saved") is not False
            or cfg.get("mode") != "scratch" or cfg.get("active_actions") != 2
            or cfg.get("actor_mean_bound") != 2.
            or contracts.get("profile") != "baseline"
            or any(k in contracts for k in ("baseline", "demonstrations"))
            or contracts["observation"].get("id") != OBSERVATION
            or contracts["observation"].get("size") != 635
            or contracts["observation"].get("layout") != observation_layout
            or contracts["action"] != dict(id=ACTION, size=26, active_actions=2)
            or any(model.get(k) != v for k, v in dict(nq=32, nv=31, nu=25,
                family="stage2_original_physical_layout_family_v1", physical_parameters=BASELINE).items())
            or bank["physical_parameters"] != BASELINE
            or env.get("task_goal") != "redistribution" or env.get("active_actions") != 2
            or env.get("original_physical_limits") is not True
            or env.get("family_contract_sha256") != worker._digest(rules)
            or env.get("source_bank_sha256") != rules["foundation"]["source_bank_sha256"]
            or env.get("registered_regions") != rules["candidate_regions"]
            or env.get("randomization_half_width") != rules["randomization_half_width"]
            or env.get("all_source_geometry_ids") != sorted(l["geometry_id"] for l in registered)
            or env.get("registered_train_geometry_ids") != sorted(
                l["geometry_id"] for l in registered if l["partition"] == "train")
            or env.get("bank_controller") != bank["controller"]
            or bank["controller"].get("reference_velocity_scale") not in (0, 1)
            or bank["controller"].get("action_scale") != .25
            or bank["controller"].get("allocation_period_intervals", 50) != 50
            or bank["controller"].get("nominal_feet_fraction", .8) != .8
            or curriculum.get("stage") != "weight_shift" or curriculum.get("task_goal") != "redistribution"
            or not trained or len(set(trained)) != len(trained)
            or any(g not in qualified or qualified[g]["partition"] != "train" for g in trained)
            or controller.get("id") != CONTROLLER or controller.get("revision") != 7
            or any(controller.get(k) != v for k, v in dict(task_goal="redistribution", target_ratio=.5,
                active_actions=2, carrier_actions=26, likelihood_channels=[0, 1],
                coordinates=["lateral_pelvis_goal_rate", "target_foot_support_intent_rate"],
                rate_scales=[.025, .5], command_bounds=[[-.1, .1], [0., 1.]],
                target_foot="per_world_LEFT_FOOT_or_RIGHT_FOOT", clearance_authority=False,
                reference_tau_s=1.5, action_scale=.25, stiffness_scale=3.,
                damping_scale=3.**.5, gain_scope="legs", gain_motor_groups=["hip", "knee", "ankle"],
                geometric_reference="cold_root_lateral_x_goal_bounded_reach_y_cold_z_and_quaternion",
                contact_targets="unchanged_cold_END_points_normals_and_shoe_rotations",
                allocation_points="current_actual_normal_force_weighted_sole_CoP_and_current_hand_sites_selected_absent_cold_anchor",
                allocation_period_intervals=50, writes_physical_root_pose=False,
                applies_root_wrench=False, attaches_feet=False, injects_planned_reactions=False).items())
            or any(env.get(k) != v for k, v in dict(horizon_s=10., inner_period_s=.02,
                policy_period_s=.2, learning_reward_scale=.02).items())
            or any(manifest.get(k, False) is not False for k in ("teacher_targets", "imitation"))):
        raise ValueError("Require current Stage2 635/two-action teacher-free baseline redistribution family/controller")
    return contracts


def export(c, budget, output, supervisor):
    """Supervised GPU-Python, CPU-only pose_opt operation; no rollout/charges.

    Caller wires operation='export', mode='pose_opt', bank_job (sealed validated
    geometry), checkpoint_job/checkpoint, and supplies its already proven budget.
    Writes exclusive portable-policy.npz and portable-policy.json; return value
    includes both hashes for the Native caller to pin via load_portable().
    """
    budget.check()
    output = Path(output)
    job = budget.job
    live = supervisor.get(job["id"])
    if (c.get("operation") != "export" or c.get("mode") != "pose_opt"
            or job.get("config") != c or live.get("config") != c or live.get("state") != "running"
            or output != output.resolve() or output != Path(job["output"])
            or output != Path(supervisor.directory)/job["id"]):
        raise ValueError("Require a proven supervised Stage2 pose export job")
    from scripts import stage2_worker as worker
    frozen = worker._checkpoint(c, supervisor)
    producer = worker._producer(supervisor, c["checkpoint_job"], ("gpu_train",),
        (c["checkpoint"]+"/manifest.json", c["checkpoint"]+"/state.npz", "result.json"))
    directory = Path(producer["output"])/c["checkpoint"]
    manifest = worker._read(directory/"manifest.json")
    if manifest.get("state_sha256") != frozen["state_sha256"]:
        raise ValueError("Sealed checkpoint state/manifest hash mismatch")
    bank = worker.load_bank(c, supervisor, validated=True)
    contracts = _contracts(manifest, bank, worker)
    evidence = worker._read(Path(producer["output"])/"result.json")
    if (evidence.get("BC_attempts") != 0 or evidence.get("complete") is not True
            or evidence.get("contracts") != contracts or evidence.get("task_goal") != "redistribution"
            or any(evidence.get(k) is not False for k in ("teacher_targets", "imitation"))):
        raise ValueError("Checkpoint producer lacks scratch/no-BC/no-teacher evidence")
    budget.check()
    # The Native interpreter never reaches these imports; CPU selection precedes
    # learner restore (which reconstructs its checkpoint tree, not a training step).
    import jax
    from boulder_v1 import gpu_learning as g
    with jax.default_device(jax.devices("cpu")[0]):
        learner, cfg, restored = g.load_checkpoint(directory, expected_contracts=contracts)
        if (restored != manifest or cfg.mode != "scratch" or cfg.active_actions != 2
                or cfg.actor_mean_bound != 2. or any(int(getattr(learner, k)) != 0
                    for k in ("bc_attempts", "bc_accepted", "bc_samples"))):
            raise ValueError("Restored learner is not the sealed scratch/no-BC actor")
        if len(learner.params["hidden"]) != 2:
            raise ValueError("Expected exactly two hidden layers")
        arrays = _arrays(dict(hidden0_w=learner.params["hidden"][0]["w"],
            hidden0_b=learner.params["hidden"][0]["b"], hidden1_w=learner.params["hidden"][1]["w"],
            hidden1_b=learner.params["hidden"][1]["b"], actor_w=learner.params["actor"]["w"],
            actor_b=learner.params["actor"]["b"], stats_count=learner.stats.count,
            stats_mean=learner.stats.mean, stats_m2=learner.stats.m2,
            actor_mean_bound=np.asarray(cfg.actor_mean_bound, np.float32)))
    budget.check()
    # Re-prove the files after restore, before publishing a portable commit marker.
    if worker._checkpoint(c, supervisor) != frozen:
        raise ValueError("Checkpoint changed during export")
    with (output/"portable-policy.npz").open("xb") as stream:
        np.savez(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    metadata = dict(schema=SCHEMA, frozen_checkpoint=frozen, config=manifest["config"],
        contracts=contracts, curriculum=manifest["curriculum"], controller_id=CONTROLLER,
        geometry_id=bank["layout"]["geometry_id"], actor_mean_bound=float(cfg.actor_mean_bound),
        active_actions=2, deterministic=True, stats_adaptation=False, teacher_targets=False,
        imitation=False, BC_attempts=0, arrays={k: list(v) for k, v in ARRAY_SHAPES.items()},
        producer_result_sha256=producer["details"]["files"]["result.json"],
        portable_policy_sha256=_sha(output/"portable-policy.npz"))
    from scripts.stage1_campaign import write_json
    write_json(output/"portable-policy.json", metadata, readonly=True)
    budget.check()
    return dict(complete=True, status="FROZEN_ACTOR_EXPORTED", frozen_checkpoint=frozen,
        files={name: _sha(output/name) for name in ("portable-policy.npz", "portable-policy.json")},
        optimizer_updates=0, policy_decisions=0, physics_intervals=0, teacher_targets=False,
        physical_valid=False)


def load_portable(path, metadata_hashes, *, observation_size=635, controller=CONTROLLER,
                  schema=SCHEMA, active_actions=2):
    """Return infer(obs)->float32[...,26], deterministic and stateless.

    path is portable-policy.npz. metadata_hashes must externally pin BOTH sibling
    filenames ('portable-policy.npz', 'portable-policy.json') to SHA256, e.g. the
    sealed export producer's details.files. No original checkpoint/JAX is needed.
    """
    shapes = array_shapes(observation_size)
    if active_actions not in (2, 3):
        raise ValueError("Unsupported portable active actions")
    path = Path(path)
    metadata_path = path.with_suffix(".json")
    for file in (path, metadata_path):
        if (file != file.resolve() or not file.is_file()
                or metadata_hashes.get(file.name) != _sha(file)):
            raise ValueError("Portable policy file/hash mismatch: " + file.name)
    metadata = json.loads(metadata_path.read_text())
    if (metadata.get("schema") != schema or metadata.get("controller_id") != controller
            or metadata.get("active_actions") != active_actions or metadata.get("actor_mean_bound") != 2.
            or metadata.get("deterministic") is not True or metadata.get("stats_adaptation") is not False
            or metadata.get("portable_policy_sha256") != _sha(path)
            or metadata.get("arrays") != {k: list(v) for k, v in shapes.items()}):
        raise ValueError("Portable policy metadata mismatch")
    with np.load(path, allow_pickle=False) as archive:
        a = _arrays(archive, observation_size)
    variance = (a["stats_m2"]/np.maximum(a["stats_count"], np.float32(1.))
        if a["stats_count"] > 1 else np.ones_like(a["stats_mean"]))
    scale = np.sqrt(np.maximum(variance, np.float32(1e-4)))

    def infer(observations):
        hidden = np.asarray(observations, np.float32)
        if hidden.ndim < 1 or hidden.shape[-1] != observation_size or not np.isfinite(hidden).all():
            raise ValueError(f"Require finite [...,{observation_size}] observations")
        hidden = np.clip((hidden-a["stats_mean"])/scale, -10., 10.)
        for i in range(2):
            hidden = np.tanh(hidden@a[f"hidden{i}_w"]+a[f"hidden{i}_b"])
        mean = hidden@a["actor_w"]+a["actor_b"]
        bound = a["actor_mean_bound"]
        action = np.tanh(bound*np.tanh(mean/bound)).astype(np.float32)
        action[..., active_actions:] = 0.
        if not np.isfinite(action).all():
            raise ValueError("Nonfinite portable actor result")
        return action

    infer.metadata = metadata
    return infer


def native_observation(model, data, scene, profile, bank, pose, measurement, controller_state):
    """Pack one float32 (635,) observation, without engine imports or queries.

    data must be the caller's fresh CURRENT endpoint solve, paired with the raw
    stage2_native._measure result (Native Limb enum keys are accepted). Baseline
    nq/nv/nu=32/31/25; actuator order equals qpos[7:]/qvel[6:]. Holds use scene
    order left_hand,left_foot,right_hand,right_foot; limb order LH,RH,LF,RF.
    All world vectors stay world-space except the 86 geometry-goal features,
    whose anchors/normals/forces use the actual pelvis frame R.T (not root quat).

    Required controller_state fields (unbatched, committed before this decision):
      reference[25], rate[25], previous_action[26] (DECODED mapper25 + support
      intent, NOT actor26), stamina[2], ticks (task-only 2ms intervals),
      ready_ticks (GPU clock: first ready endpoint=0, increment only while both
      current and previous endpoints are ready), source[4] (scene hold indices),
      target_foot ('LEFT_FOOT' or 'RIGHT_FOOT'),
      commands[3] (world lateral metres, support fraction, clearance=0 by default),
      raw_action[3], mapper_target_reference[25], mapper_virtual_root_position[3],
      mapper_valid, mapper_valid_fraction, cached_low_Nm[25], cached_high_Nm[25],
      low_valid, high_valid, allocation_last_tick (same task clock),
      cached_feedforward_Nm[25] (committed unperturbed blend, not recomputed intent).
    Optional base-owner fields: separated[4]=False, support_ticks[4]=0,
      forbidden[4,4]=False, release_ticks[2]=0, admitted=True,
      skill_complete=False, perturb=False, bank_index=0, nworld=1,
      task_goal='redistribution' (or explicit 'unload', clearance in [0,.01]). Explicit
      values are preserved; partial force relief never implies separation/time.
      ready_previous is caller-owned bookkeeping and is not an observation.
    Cold hand/foot FK frames are NOT required: this ABI observes actual sites,
    canonical hold geometry and the supplied mapper outputs, not cold frames.
    No future/end projection, manager access, force query or state mutation.
    """
    from boulder_v1.contact_geometry import canonical_geometry

    s, m = controller_state, measurement

    def array(value, shape, name):
        result = np.asarray(value)
        if result.shape != shape or result.dtype.kind not in "fbiu" or not np.isfinite(result).all():
            raise ValueError("Missing/invalid finite " + name)
        return result.astype(np.float32)

    def state(name, shape):
        return array(s[name], shape, name)

    def limbs(records):
        return {getattr(k, "value", k): v for k, v in records.items()}

    if ((model.nq, model.nv, model.nu) != (32, 31, 25) or s.get("nworld", 1) != 1
            or float(model.opt.timestep) != .002 or not m["finite"]):
        raise ValueError("Require finite one-world baseline endpoint measurement")
    physical = profile.to_dict()
    if physical != BASELINE or bank["physical_parameters"] != physical:
        raise ValueError("Only the unchanged baseline physical profile is supported")
    index = s.get("bank_index", 0)
    if type(index) is not int or index < 0 or bank["starts"][index] != pose:
        raise ValueError("Pose/bank index mismatch")
    regions = tuple(scene.contact_regions)
    if tuple(r.id for r in regions) != HOLDS:
        raise ValueError("Stage2 four-hold order mismatch")
    source_raw = np.asarray(s["source"])
    if source_raw.shape != (4,) or source_raw.dtype.kind not in "iu" or np.any((source_raw < 0) | (source_raw >= 4)):
        raise ValueError("Require four integer source hold indices")
    source = source_raw.astype(int)
    intent = {getattr(k, "value", k): v for k, v in scene.start_configuration.items()}
    if [HOLDS[i] for i in source] != [intent[l] for l in LIMBS]:
        raise ValueError("Source is not the actual unchanged scene support assignment")
    if s["target_foot"] not in LIMBS[2:]:
        raise ValueError("Require an explicit target foot")
    moving = LIMBS.index(s["target_foot"])
    commands = state("commands", (3,))
    task_goal = s.get("task_goal", "redistribution")
    if (task_goal not in ("redistribution", "unload")
            or not (-.1 <= commands[0] <= .1 and 0 <= commands[1] <= 1)
            or not (0 <= commands[2] <= .01 if task_goal == "unload" else commands[2] == 0)):
        raise ValueError("Require bounded task commands; redistribution has zero clearance")
    for name in ("ticks", "ready_ticks", "allocation_last_tick"):
        if not isinstance(s[name], (int, np.integer)) or isinstance(s[name], (bool, np.bool_)):
            raise ValueError("Require integer task-clock " + name)
    if s["ticks"] < 0 or s["ready_ticks"] < 0 or s["allocation_last_tick"] > s["ticks"]:
        raise ValueError("Invalid task clock")
    joints = np.asarray(model.actuator_trnid)[:, 0]
    if (not np.array_equal(model.jnt_qposadr[joints], np.arange(7, 32))
            or not np.array_equal(model.jnt_dofadr[joints], np.arange(6, 31))):
        raise ValueError("Motor ordering mismatch")
    gear = array(np.abs(model.actuator_gear[:, 0]), (25,), "gear")
    if np.any(gear <= 0):
        raise ValueError("Require positive motor gears")
    ranges = array(model.jnt_range[joints], (25, 2), "ranges")
    upper = np.array([any(part in model.joint(int(j)).name for part in
        ("shoulder", "elbow", "wrist")) for j in joints])
    root = model.body("climber_root").id
    rotation = array(data.xmat[root].reshape(3, 3), (3, 3), "pelvis rotation")
    position = array(data.xpos[root], (3,), "pelvis position")
    sites = [model.site(l.lower()+"_site").id for l in LIMBS]
    geoms = [model.geom(l.lower()+"_geom").id for l in LIMBS]
    hold_geoms = [model.geom("geom_"+r.id).id for r in regions]
    shoe_rotation = array(np.asarray(data.geom_xmat)[geoms[2:]].reshape(2, 3, 3), (2, 3, 3), "shoe rotations")
    shoe_position = array(np.asarray(data.geom_xpos)[geoms[2:]], (2, 3), "shoe positions")
    shoe_sizes = array(np.asarray(model.geom_size)[geoms[2:]], (2, 3), "shoe sizes")
    if np.any(shoe_sizes <= 0):
        raise ValueError("Require positive shoe half sizes")
    geometry = [canonical_geometry(r) for r in regions]
    targets = [model.site(("site_step_" if i >= 2 and "STEP" in regions[h].affordances
        else "site_")+regions[h].id).id for i, h in enumerate(source)]
    delta = array(np.asarray(data.site_xpos)[targets]-np.asarray(data.site_xpos)[sites], (4, 3), "target deltas")
    stamina = state("stamina", (2,))
    if np.any((stamina < 0) | (stamina > 1)):
        raise ValueError("Invalid stamina")
    hands, feet = limbs(m["hands"]), limbs(m["feet"])
    hand_active, hand_rows, hand_hold, hand_load = [], [], [], []
    quality = np.array([r.grip_quality for r in regions], np.float32)
    for i, limb in enumerate(LIMBS[:2]):
        hand = hands[limb]
        load = float(np.linalg.norm(array(hand["equality_force_world_on_actor_N"], (3,), "hand reaction")))
        cap = float(hand["capacity_N"])
        capture = hand["geometry"]
        array([hand["load_N"], cap, capture["penetration_m"], capture["signed_geom_distance_m"]], (4,), "hand capture")
        if (not hand["active"] or not hand["valid"] or not 0 <= load <= cap
                or not np.isclose(load, hand["load_N"], rtol=1e-6, atol=1e-5)
                or not np.isclose(cap, physical["grip_capacity"]*quality[source[i]]*stamina[i], rtol=1e-5)
                or capture["penetration_m"] >= .001 or capture["signed_geom_distance_m"] > .01):
            raise ValueError("Missing actual valid bounded three-row hand attachment")
        hand_active.append(1.)
        hand_rows.append(3.)
        hand_hold.append(source[i])
        hand_load.append(load)
    capacity = physical["grip_capacity"]*quality[hand_hold]*stamina
    contacts = np.zeros((4, 4), np.float32)
    assembled = np.zeros(4, np.float32)
    raw = m["native_contacts"]
    if len(raw) != int(data.ncon):
        raise ValueError("Incomplete current Native raw contact measurement")
    for row in raw:
        pair = row["geom_ids"]
        if len(pair) != 2:
            raise ValueError("Invalid raw contact geom pair")
        array(row["point_world_m"], (3,), "raw contact point")
        array(row["wrench_contact_frame_on_geom2"], (6,), "raw contact wrench")
        for i, gid in enumerate(geoms):
            if gid in pair:
                assembled[i] += 1  # GPU counts all live pairs, even unassembled/zero-force.
                other = pair[1] if pair[0] == gid else pair[0]
                if other in hold_geoms:
                    contacts[i, hold_geoms.index(other)] += 1
    force = np.zeros((2, 4), np.float32)
    slip, utilization = np.zeros_like(force), np.zeros_like(force)
    patch = np.zeros((2, 8), np.float32)
    bad = bool(m["unintended_contacts"])
    for f, limb in enumerate(LIMBS[2:]):
        sensor = feet[limb]["sensor"]
        if not sensor.measurement_valid:
            raise ValueError("Missing valid actual foot sensor measurement")
        total, weighted = np.float32(0), np.zeros(7, np.float32)
        for c in sensor.contacts:
            array([c.normal_force, c.tangential_force, c.tangential_speed, c.friction,
                c.friction_utilization], (5,), "foot contact")
            point = array(c.point, (3,), "foot contact point")
            if c.region_id not in HOLDS or c.shoe_geom != limb.lower()+"_geom":
                if c.normal_force > 1e-6:
                    bad = True
                continue
            h = HOLDS.index(c.region_id)
            matching = [r for r in raw if set(r["geom_ids"]) == {geoms[f+2], hold_geoms[h]}
                and np.allclose(r["point_world_m"], point, rtol=0, atol=1e-7)]
            if not matching:
                raise ValueError("Foot sensor contact has no matching actual raw geom pair")
            live = any(r["efc_address"] >= 0 for r in matching)
            if not live:
                continue
            if c.admissible:
                force[f, h] += c.normal_force
                local = (point-shoe_position[f])@shoe_rotation[f]/shoe_sizes[f]
                if local[2] <= -.8:
                    medial = local[0]*(1. if f == 0 else -1.)
                    bands = np.array([local[1] >= .6, local[1] <= -.6, medial >= .6, medial <= -.6])
                    weighted += np.float32(c.normal_force)*np.r_[local, bands]
                    total += np.float32(c.normal_force)
            if c.normal_force > 1e-6:
                slip[f, h] = max(slip[f, h], c.tangential_speed)
                utilization[f, h] = max(utilization[f, h], c.friction_utilization)
                bad |= not c.admissible
        # A missing sensor record cannot silently turn a real loaded pair into zero.
        for row in raw:
            if geoms[f+2] in row["geom_ids"]:
                other = next(g for g in row["geom_ids"] if g != geoms[f+2])
                if other in hold_geoms and not any(c.surface_geom == "geom_"+HOLDS[hold_geoms.index(other)]
                        and np.allclose(c.point, row["point_world_m"], rtol=0, atol=1e-7) for c in sensor.contacts):
                    raise ValueError("Actual shoe/hold contact missing from foot sensor")
        if total > 0:
            patch[f, :7], patch[f, 7] = weighted/max(total, np.float32(1e-12)), 1.
    external = array(m["external_world_on_actor_N"], (4, 3), "actual external forces")
    valid = np.r_[np.ones(2, bool), (force[np.arange(2), source[2:]] > 5.)
        & (slip[np.arange(2), source[2:]] <= .01)] & ~np.bool_(bad)
    separated = array(s.get("separated", np.zeros(4, bool)), (4,), "separated")
    support_ticks = array(s.get("support_ticks", np.zeros(4, int)), (4,), "support ticks")
    admitted = bool(s.get("admitted", True))
    phase = 0 if not admitted else 3 if separated[moving] else 1
    torque = array(data.qfrc_actuator[6:], (25,), "actual actuator torque")/gear
    eye = np.eye(4, dtype=np.float32)
    values = [array(data.qpos, (32,), "qpos"), array(data.qvel, (31,), "qvel"),
        state("reference", (25,)), state("rate", (25,)), state("previous_action", (26,)),
        delta, eye[source], eye[source], eye[moving], np.eye(6, dtype=np.float32)[phase], stamina,
        np.asarray(hand_load)/850., capacity/850., force/800., slip, separated,
        np.maximum(support_ticks-1, 0)*.002, [s["ready_ticks"]*.002], [s["ticks"]*.002],
        [v for k, v in physical.items() if k not in ("name", "power_scale")], torque, ranges,
        array(s.get("forbidden", np.zeros((4, 4), bool)), (4, 4), "forbidden"), contacts > 0,
        array(s.get("release_ticks", np.zeros(2, int)), (2,), "release ticks")*.002,
        [admitted], [s.get("skill_complete", False)], utilization,
        [r.friction for r in regions], quality, hand_active, np.asarray(hand_rows)/3.,
        shoe_rotation[:, :, 1:], patch,
        array(data.subtree_com[root]-shoe_position, (2, 3), "COM relative to shoes"),
        [np.sum(torque**2*upper)]]
    goal = bank["reward"]["pelvis_goal_z"]
    reach = bank["reward"].get("reach_s", 4.)
    values += [array(pose["qpos"], (32,), "cold bank qpos")[7:], state("cached_feedforward_Nm", (25,))/gear,
        [max(0., 1.-s["ticks"]/5000)], [bool(s.get("perturb", False)) and 1000 <= s["ticks"] < 1050],
        [goal, goal-position[2], max(0., reach-s["ticks"]*.002)]]
    anchors, normals, support, sizes, shapes = [], [], [], [], []
    for h in source:
        region, g = regions[h], geometry[h]
        hand = region.half_size is None
        anchors.append((np.asarray(g.hand_frame.position if hand else g.foot_frame.position)-position)@rotation)
        normals.append(np.asarray(region.normal)@rotation)
        support.append(np.asarray(region.normal if hand else g.foot_surface_frame.normal)@rotation)
        sizes.append([region.radius]*3 if hand else region.half_size)
        shapes.append([1., 0.] if hand else [0., 1.])
    geometry_features = np.concatenate((anchors, normals, support, sizes, shapes), axis=1)
    present = np.r_[np.asarray(hand_active) > 0, assembled[2:] > 0]
    measured = np.column_stack((present, valid, external@rotation, np.r_[0., 0., slip.max(axis=1)]))
    values += [geometry_features, measured, np.eye(2, dtype=np.float32)[moving-2],
        [.5, 0., .5, commands[0]] if task_goal == "redistribution" else [0., .0002, .5, commands[0]],
        commands, state("raw_action", (3,)),
        state("mapper_target_reference", (25,)), state("mapper_virtual_root_position", (3,)),
        [s["mapper_valid"], s["mapper_valid_fraction"]], state("cached_low_Nm", (25,))/gear,
        state("cached_high_Nm", (25,))/gear, [s["low_valid"], s["high_valid"],
            s["allocation_last_tick"]*.002, (s["ticks"]-s["allocation_last_tick"])*.002]]
    result = np.concatenate([np.asarray(v, np.float32).reshape(-1) for v in values])
    if result.shape != (635,) or not np.isfinite(result).all():
        raise ValueError("Invalid Native 635-feature observation")
    return result
