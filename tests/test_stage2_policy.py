"""Synthetic files and CPU arithmetic only; no accounts, history, or engines.

Native-only run: python -B tests/test_stage2_policy.py (JAX cases skip if absent).
GPU-venv arithmetic: JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' python -B ...
The GPU observation methods are extracted verbatim by AST, excluding ALL engine
imports/constructors. This tests actual source math on object.__new__ fake owners.
"""
import ast
from collections import namedtuple
from contextlib import nullcontext
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace as S
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import stage2_policy as p
from scripts import stage2_worker as w

IMPORT = __import__


def no_engines(name, *args, **kwargs):
    if name.split(".")[0] in ("mujoco", "warp", "torch", "jax", "optax"):
        raise AssertionError("Forbidden backend import: " + name)
    return IMPORT(name, *args, **kwargs)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def pure_package():
    """Package facade prevents boulder_v1.__init__ importing Native transitively."""
    pkg = ModuleType("boulder_v1")
    pkg.__path__ = [str(ROOT/"src/boulder_v1")]
    return pkg


def blocks():
    offset, result = 0, {}
    for name, size in p.OBSERVATION_BLOCKS:
        result[name] = slice(offset, offset+size)
        offset += size
    assert offset == 635
    return result


def scene_document():
    rows = []
    for i, name in enumerate(p.HOLDS):
        hand = "hand" in name
        rows.append(dict(id=name, source_type="HOLD", position=[-.3+.2*i, .05*i, 1.4 if hand else .25],
            normal=[0., -1., 0.], affordances=["GRASP" if hand else "STEP"], radius=.04,
            half_size=None if hand else [.07, .025, .03], friction=1.+i*.1, grip_quality=.95-i*.1))
    return dict(scale=1., contact_regions=rows, walls=[],
        start_configuration=dict(zip(p.LIMBS, ("left_hand", "right_hand", "left_foot", "right_foot"))))


def weights(count=17.):
    rng = np.random.default_rng(714)
    result = {k: rng.normal(0., .06, size=shape).astype(np.float32) for k, shape in p.ARRAY_SHAPES.items()}
    result["stats_count"] = np.asarray(count, np.float32)
    result["stats_m2"] = np.linspace(0., 50., 635, dtype=np.float32)
    result["actor_mean_bound"] = np.asarray(2., np.float32)
    # Exercise latent bound and final tanh, not just the small linear regime.
    result["actor_b"] = np.linspace(-5., 5., 26, dtype=np.float32)
    return result


def learner(a):
    return S(params=dict(hidden=[dict(w=a["hidden0_w"], b=a["hidden0_b"]),
        dict(w=a["hidden1_w"], b=a["hidden1_b"])], actor=dict(w=a["actor_w"], b=a["actor_b"]),
        log_std=np.zeros(26, np.float32), critic=dict(w=np.ones((128, 1), np.float32), b=np.zeros(1, np.float32))),
        stats=S(count=a["stats_count"], mean=a["stats_mean"], m2=a["stats_m2"]),
        bc_attempts=0, bc_accepted=0, bc_samples=0)


class PureTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("builtins.__import__", side_effect=no_engines))
        self.enterContext(patch.dict(sys.modules, {"boulder_v1": pure_package()}))
        self.schema = module("boulder_v1.schema", ROOT/"src/boulder_v1/schema.py")
        self.geometry = module("boulder_v1.contact_geometry", ROOT/"src/boulder_v1/contact_geometry.py")

    def fixture(self, foot="LEFT_FOOT"):
        document = scene_document()
        regions = [S(**r) for r in document["contact_regions"]]
        scene = S(contact_regions=regions, start_configuration={self.schema.Limb(k): v
            for k, v in document["start_configuration"].items()})
        profile = self.schema.ClimberProfile("baseline")
        q0 = np.r_[.02, -.4, .8, 1., 0., 0., 0., np.linspace(-.4, .6, 25)]
        pose = dict(id="synthetic", qpos=q0.tolist())
        bank = dict(starts=[pose], physical_parameters=profile.to_dict(), reward=dict(pelvis_goal_z=.73, reach_s=3.4))
        names = ["waist_yaw", "waist_pitch", "waist_roll"]
        for side in ("left", "right"):
            names += [side+"_"+j for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist")]
        for side in ("left", "right"):
            names += [side+"_"+j for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
        site_ids = {l.lower()+"_site": i for i, l in enumerate(p.LIMBS)}
        for h, r in enumerate(regions):
            site_ids["site_"+r.id] = 4+h
            if "STEP" in r.affordances:
                site_ids["site_step_"+r.id] = 8+h
        geom_ids = {l.lower()+"_geom": i for i, l in enumerate(p.LIMBS)}
        geom_ids.update({"geom_"+r.id: i+4 for i, r in enumerate(regions)})
        model = S(nq=32, nv=31, nu=25, opt=S(timestep=.002),
            actuator_trnid=np.column_stack((np.arange(25), np.zeros(25, int))),
            jnt_qposadr=np.arange(7, 32), jnt_dofadr=np.arange(6, 31),
            actuator_gear=np.linspace(30., 90., 25)[:, None],
            jnt_range=np.column_stack((np.linspace(-2., -1., 25), np.linspace(1., 2., 25))),
            geom_size=np.tile([.04, .08, .03], (8, 1)),
            body=lambda name: S(id=1), site=lambda name: S(id=site_ids[name]),
            geom=lambda name: S(id=geom_ids[name]), joint=lambda i: S(name=names[i]))
        angle = .31
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0.], [np.sin(angle), np.cos(angle), 0.], [0., 0., 1.]])
        site_xpos = np.arange(36).reshape(12, 3)/17.
        data = S(qpos=q0+np.linspace(.001, .015, 32), qvel=np.linspace(-.08, .12, 31),
            qfrc_actuator=np.r_[np.zeros(6), np.linspace(-2., 3., 25)],
            xpos=np.array([[0., 0., 0.], [.07, -.39, .77]]), xmat=np.array([np.eye(3), rotation]).reshape(2, 9),
            site_xpos=site_xpos, geom_xpos=np.arange(24).reshape(8, 3)/20.,
            geom_xmat=np.tile(np.eye(3).reshape(1, 9), (8, 1)), subtree_com=np.array([[0., 0., 0.], [.11, -.13, 1.05]]))
        state = dict(reference=np.linspace(.01, .25, 25), rate=np.linspace(-.02, .03, 25),
            previous_action=np.linspace(-.4, .3, 26), stamina=np.array([.91, .83]), ticks=1030, ready_ticks=201,
            source=np.array([0, 2, 1, 3]), target_foot=foot, commands=np.array([-.037, .42, 0.]),
            raw_action=np.array([.2, -.3, 0.]), mapper_target_reference=np.linspace(-.2, .1, 25),
            mapper_virtual_root_position=np.array([-.017, -.4, .8]), mapper_valid=True, mapper_valid_fraction=.87,
            cached_low_Nm=np.linspace(-2., 1., 25), cached_high_Nm=np.linspace(3., -.2, 25),
            cached_feedforward_Nm=np.linspace(.4, 1.3, 25), low_valid=True, high_valid=False,
            allocation_last_tick=1000, perturb=True)
        raw, feet, hands = [], {}, {}
        for i, l in enumerate(p.LIMBS[:2]):
            reaction = np.array([13.+i, -7.*i, 20.-i])
            hands[self.schema.Limb(l)] = dict(active=True, valid=True, load_N=np.linalg.norm(reaction),
                capacity_N=850.*regions[state["source"][i]].grip_quality*state["stamina"][i],
                equality_force_world_on_actor_N=reaction,
                geometry=dict(penetration_m=0., signed_geom_distance_m=.003))
        for f, l in enumerate(p.LIMBS[2:]):
            cs = []
            # Three loaded sole points and one admissible side point excluded from
            # the sole patch. Medial bands flip for RF; bands deliberately overlap.
            for j, (local, force) in enumerate((([.8, .7, -1.], 12.), ([-.7, -.8, -1.], 6.),
                    ([.1, .2, -1.], 3.), ([.4, .1, 0.], 2.))):
                point = data.geom_xpos[f+2]+np.asarray(local)*model.geom_size[f+2]
                h = int(state["source"][f+2])
                cs.append(S(region_id=p.HOLDS[h], shoe_geom=l.lower()+"_geom", surface_geom="geom_"+p.HOLDS[h],
                    point=point, normal_force=force+f, tangential_force=force*.12, tangential_speed=.001*(j+f),
                    friction=.9, friction_utilization=(force*.12)/(.9*(force+f)), admissible=True))
                raw.append(dict(geom_ids=(h+4, f+2) if j % 2 else (f+2, h+4), point_world_m=point.copy(),
                    wrench_contact_frame_on_geom2=np.array([force+f, force*.12, 0., 0., 0., 0.]), efc_address=20+j))
            # Live zero-force / unassembled contact still counts as presence.
            point = data.geom_xpos[f+2]+[.01, 0., -.03]
            cs.append(S(region_id="left_hand", shoe_geom=l.lower()+"_geom", surface_geom="geom_left_hand",
                point=point, normal_force=0., tangential_force=0., tangential_speed=.17,
                friction=.8, friction_utilization=0., admissible=False))
            raw.append(dict(geom_ids=(f+2, 4), point_world_m=point,
                wrench_contact_frame_on_geom2=np.zeros(6), efc_address=-1))
            feet[self.schema.Limb(l)] = dict(sensor=S(contacts=cs, measurement_valid=True))
        # Contact presence is not hand attachment activity.
        raw.append(dict(geom_ids=(0, 4), point_world_m=np.zeros(3),
            wrench_contact_frame_on_geom2=np.zeros(6), efc_address=-1))
        data.ncon = len(raw)
        measurement = dict(finite=True, hands=hands, feet=feet, native_contacts=raw, unintended_contacts=[],
            external_world_on_actor_N=np.array([[15., -2., 30.], [-4., 11., 22.], [6., -3., 23.], [-2., 5., 27.]]))
        return model, data, scene, profile, bank, pose, measurement, state

    def test_import_load_and_numpy_inference_need_no_backends(self):
        reloaded = module("stage2_policy_import_test", ROOT/"scripts/stage2_policy.py")
        self.assertEqual(reloaded.SCHEMA, p.SCHEMA)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"portable-policy.npz"
            a = weights()
            hashes = self.portable(path, a)
            infer = p.load_portable(path, hashes)
            obs = np.linspace(-1e4, 1e4, 635, dtype=np.float32)
            mean = np.clip((obs-a["stats_mean"])/np.sqrt(np.maximum(a["stats_m2"]/a["stats_count"], 1e-4)), -10., 10.)
            mean = np.tanh(mean@a["hidden0_w"]+a["hidden0_b"])
            mean = np.tanh(mean@a["hidden1_w"]+a["hidden1_b"])
            mean = mean@a["actor_w"]+a["actor_b"]
            expected = np.tanh(2.*np.tanh(mean/2.))
            expected[2:] = 0.
            np.testing.assert_allclose(infer(obs), expected, atol=1e-7)
            before = a["stats_mean"].copy()
            self.assertEqual(infer(obs).dtype, np.float32)
            np.testing.assert_array_equal(infer(np.stack([obs, obs]))[0], infer(obs))
            np.testing.assert_array_equal(infer(obs)[2:], 0.)
            np.testing.assert_array_equal(before, a["stats_mean"])
            for invalid in (np.zeros(634), np.full(635, np.nan), np.zeros((635, 1))):
                with self.assertRaises(ValueError):
                    infer(invalid)

    def portable(self, path, a):
        with path.open("xb") as stream:
            np.savez(stream, **a)
        metadata = dict(schema=p.SCHEMA, controller_id=p.CONTROLLER, active_actions=2, actor_mean_bound=2.,
            deterministic=True, stats_adaptation=False, portable_policy_sha256=p._sha(path),
            arrays={k: list(v) for k, v in p.ARRAY_SHAPES.items()})
        path.with_suffix(".json").write_text(json.dumps(metadata))
        return {f.name: p._sha(f) for f in (path, path.with_suffix(".json"))}

    def test_portable_rejects_missing_pins_tampering_and_invalid_arrays(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"portable-policy.npz"
            hashes = self.portable(path, weights())
            for pins in ({}, {path.name: hashes[path.name]}, hashes | {path.name: "0"*64},
                    hashes | {"portable-policy.json": "0"*64}):
                with self.assertRaises(ValueError):
                    p.load_portable(path, pins)
            with path.open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaises(ValueError):
                p.load_portable(path, hashes)
        for key, value in (("actor_w", np.zeros((128, 2), np.float32)), ("stats_count", np.float32(-1)),
                ("stats_m2", np.full(635, np.nan, np.float32)), ("actor_mean_bound", np.float32(0.)),
                ("stats_mean", np.zeros(635, np.float64)), ("stats_m2", -np.ones(635, np.float32))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                p._arrays(weights() | {key: value})

    def test_manual_all_blocks_and_both_feet(self):
        b = blocks()
        for foot in p.LIMBS[2:]:
            args = self.fixture(foot)
            model, d, scene, profile, bank, pose, m, s = args
            before = deepcopy(args)
            obs = p.native_observation(*args)
            self.assertEqual(obs.shape, (635,))
            self.assertEqual(obs.dtype, np.float32)
            gear = model.actuator_gear[:, 0]
            expected = dict(qpos=d.qpos, qvel=d.qvel, reference=s["reference"], rate=s["rate"],
                previous_action=s["previous_action"], target_delta=d.site_xpos[[4, 6, 9, 11]]-d.site_xpos[:4],
                assigned=np.eye(4)[[0, 2, 1, 3]], goals=np.eye(4)[[0, 2, 1, 3]],
                moving=np.eye(4)[p.LIMBS.index(foot)], phase=np.eye(6)[1], stamina=s["stamina"],
                hand_load=[np.sqrt(569.)/850., np.sqrt(606.)/850.],
                capacity=np.array([.95, .75])*s["stamina"], foot_force=np.array([[0, 23, 0, 0], [0, 0, 0, 27]])/800.,
                foot_slip=[[0., .003, 0., 0.], [0., 0., 0., .004]], separated=np.zeros(4), support_time=np.zeros(4),
                readiness=[.402], age=[2.06], profile=list(p.BASELINE.values())[1:11]+list(p.BASELINE.values())[12:],
                torque=d.qfrc_actuator[6:]/gear, ranges=model.jnt_range, forbidden=np.zeros((4, 4)),
                contact_presence=[[1, 0, 0, 0], [0, 0, 0, 0], [1, 1, 0, 0], [1, 0, 0, 1]],
                release_time=[0, 0], admitted=[1], skill_complete=[0],
                friction_utilization=[[0, .12/.9, 0, 0], [0, 0, 0, .12/.9*12/13]],
                hold_friction=[1., 1.1, 1.2, 1.3], hold_quality=[.95, .85, .75, .65], hand_active=[1, 1], hand_rows=[1, 1],
                shoe_toe_and_sole_axes=np.tile(np.eye(3)[:, 1:], (2, 1, 1)),
                sole_contact_patch=[[.8*12/21-.7*6/21+.1*3/21, .7*12/21-.8*6/21+.2*3/21, -1, 12/21, 6/21, 12/21, 6/21, 1],
                    [.8*13/24-.7*7/24+.1*4/24, .7*13/24-.8*7/24+.2*4/24, -1, 13/24, 7/24, 7/24, 13/24, 1]],
                COM_relative_to_shoes=d.subtree_com[1]-d.geom_xpos[2:4],
                upper_squared_normalized_torque=[np.sum((d.qfrc_actuator[9:19]/gear[3:13])**2)],
                stance_original_motor_reference=pose["qpos"][7:], stance_cached_feedforward=s["cached_feedforward_Nm"]/gear,
                stance_horizon_remaining=[.794], stance_perturb_active=[1], resting_goal_context=[.73, -.04, 1.34],
                weight_shift_commands=s["commands"], weight_shift_raw_action=s["raw_action"],
                weight_shift_mapper_reference=s["mapper_target_reference"],
                weight_shift_mapper_virtual_root=s["mapper_virtual_root_position"], weight_shift_mapper_status=[1., .87],
                weight_shift_cached_low_high=np.r_[s["cached_low_Nm"]/gear, s["cached_high_Nm"]/gear],
                weight_shift_cache_status=[1., 0., 2., .06])
            # Independent canonical frame formulas for this simple -Y-normal scene.
            R, position = d.xmat[1].reshape(3, 3), d.xpos[1]
            geometry = []
            for h in s["source"]:
                r = scene.contact_regions[h]
                hand = r.half_size is None
                anchor = np.array(r.position)+([0., -.046, 0.] if hand else [0., 0., .041])
                geometry.extend(np.r_[(anchor-position)@R, np.array([0., -1., 0.])@R,
                    np.array([0., -1., 0.] if hand else [0., 0., 1.])@R,
                    [.04]*3 if hand else [.07, .025, .03], [1., 0.] if hand else [0., 1.]])
            actual = []
            for i, force in enumerate(m["external_world_on_actor_N"]):
                actual.extend(np.r_[1., 1., force@R, [0., 0., .003, .004][i]])
            expected["weight_shift_geometry_goal"] = np.r_[geometry, actual,
                [1., 0.] if foot == "LEFT_FOOT" else [0., 1.], [.5, 0., .5, -.037]]
            self.assertEqual(set(expected), set(b))
            for key, value in expected.items():
                with self.subTest(foot=foot, block=key):
                    np.testing.assert_allclose(obs[b[key]], np.asarray(value).ravel(), rtol=2e-6, atol=2e-7)
            np.testing.assert_array_equal(d.qpos, before[1].qpos)
            np.testing.assert_array_equal(s["reference"], before[-1]["reference"])
            np.testing.assert_array_equal(m["external_world_on_actor_N"], before[-2]["external_world_on_actor_N"])

    def test_explicit_owner_state_not_inferred_from_partial_force_relief(self):
        args = self.fixture()
        s = args[-1]
        s.update(separated=[0, 0, 1, 0], support_ticks=[0, 1, 12, 33], release_ticks=[10, 5],
            forbidden=np.eye(4, dtype=bool), admitted=False, skill_complete=True, perturb=False)
        obs, b = p.native_observation(*args), blocks()
        for field, expected in dict(separated=[0, 0, 1, 0], support_time=[0, 0, .022, .064],
                release_time=[.02, .01], forbidden=np.eye(4), admitted=[0], skill_complete=[1],
                phase=np.eye(6)[0], stance_perturb_active=[0]).items():
            np.testing.assert_allclose(obs[b[field]], np.asarray(expected).ravel(), atol=1e-7)
        s["admitted"] = True
        np.testing.assert_array_equal(p.native_observation(*args)[b["phase"]], np.eye(6)[3])

    def test_lightly_loaded_or_absent_foot_does_not_invent_separation(self):
        b = blocks()
        for absent in (False, True):
            args = self.fixture()
            data, m = args[1], args[-2]
            sensor = m["feet"][self.schema.Limb.LEFT_FOOT]["sensor"]
            if absent:
                sensor.contacts = []
                m["native_contacts"] = [r for r in m["native_contacts"] if 2 not in r["geom_ids"]]
                data.ncon = len(m["native_contacts"])
                m["external_world_on_actor_N"][2] = 0.
            else:
                for c in sensor.contacts:
                    if c.admissible:
                        c.normal_force, c.tangential_force, c.friction_utilization = .5, .01, .01/(.9*.5)
            observed = p.native_observation(*args)
            np.testing.assert_array_equal(observed[b["separated"]], 0.)
            np.testing.assert_array_equal(observed[b["support_time"]], 0.)
            geometry_goal = observed[b["weight_shift_geometry_goal"]]
            self.assertEqual(geometry_goal[56+2*6], 0. if absent else 1.)
            self.assertEqual(geometry_goal[56+2*6+1], 0.)
            self.assertEqual(observed[b["foot_force"]][1], 0. if absent else 2./800.)

    def test_missing_or_nonfinite_measurement_fails_closed(self):
        for change in ("hands", "sensor", "raw", "external", "invalid_hand", "invalid_foot", "capture", "missing_contact", "raw_coverage"):
            args = list(self.fixture())
            m = args[-2]
            if change == "hands":
                m["hands"].clear()
            elif change == "sensor":
                del next(iter(m["feet"].values()))["sensor"]
            elif change == "raw":
                del m["native_contacts"]
            elif change == "external":
                m["external_world_on_actor_N"][0, 0] = np.nan
            elif change == "invalid_hand":
                next(iter(m["hands"].values()))["active"] = False
            elif change == "invalid_foot":
                next(iter(m["feet"].values()))["sensor"].measurement_valid = False
            elif change == "capture":
                next(iter(m["hands"].values()))["geometry"]["penetration_m"] = .002
            elif change == "raw_coverage":
                m["native_contacts"].pop()
            else:
                next(iter(m["feet"].values()))["sensor"].contacts.pop()
            with self.subTest(change=change), self.assertRaises((ValueError, KeyError)):
                p.native_observation(*args)


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("builtins.__import__", side_effect=no_engines))
        self.enterContext(patch.dict(sys.modules, {"boulder_v1": pure_package()}))
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        api = w._curriculum()
        rules = deepcopy(api.contract())
        base = scene_document()
        rules["foundation"]["geometry_id"] = api.geometry_id(base)
        self.enterContext(patch.object(api, "contract", return_value=rules))
        layout = api.layout_candidate(base, "anchor15")
        model_hash = __import__("hashlib").sha256(b"<synthetic/>").hexdigest()
        layout.update(model_sha256=model_hash, profile_sha256=w._digest(p.BASELINE))
        bank = dict(fixture="symmetric_slope15", layout=layout, model_xml_sha256=model_hash,
            fixture_metadata=dict(scene=layout["scene"], mjcf_xml="<synthetic/>", model_xml_sha256=model_hash, profile=p.BASELINE),
            physical_parameters=p.BASELINE, controller=dict(action_scale=.25, reference_velocity_scale=0))
        registered = [api.layout_candidate(base, r["id"]) for r in rules["candidate_regions"]]
        observed = {k: [v.start, v.stop] for k, v in blocks().items()}
        contract = dict(model_abi=dict(nq=32, nv=31, nu=25, family="stage2_original_physical_layout_family_v1",
            physical_parameters=p.BASELINE, foundation_model_sha256=model_hash),
            observation=dict(id=p.OBSERVATION, size=635, layout=observed),
            action=dict(id=p.ACTION, size=26, active_actions=2), profile="baseline",
            environment=dict(task_goal="redistribution", active_actions=2, original_physical_limits=True,
                family_contract_sha256=w._digest(rules), source_bank_sha256=rules["foundation"]["source_bank_sha256"],
                registered_regions=rules["candidate_regions"], randomization_half_width=rules["randomization_half_width"],
                all_source_geometry_ids=sorted(l["geometry_id"] for l in registered),
                registered_train_geometry_ids=sorted(l["geometry_id"] for l in registered if l["partition"] == "train"),
                bank_controller=bank["controller"], horizon_s=10., inner_period_s=.02, policy_period_s=.2, learning_reward_scale=.02,
                controller=dict(id=p.CONTROLLER, revision=7, task_goal="redistribution", target_ratio=.5,
                    active_actions=2, carrier_actions=26, likelihood_channels=[0, 1], clearance_authority=False,
                    coordinates=["lateral_pelvis_goal_rate", "target_foot_support_intent_rate"],
                    rate_scales=[.025, .5], command_bounds=[[-.1, .1], [0., 1.]],
                    target_foot="per_world_LEFT_FOOT_or_RIGHT_FOOT", reference_tau_s=1.5, action_scale=.25,
                    stiffness_scale=3., damping_scale=3.**.5, gain_scope="legs", gain_motor_groups=["hip", "knee", "ankle"],
                    geometric_reference="cold_root_lateral_x_goal_bounded_reach_y_cold_z_and_quaternion",
                    contact_targets="unchanged_cold_END_points_normals_and_shoe_rotations",
                    allocation_points="current_actual_normal_force_weighted_sole_CoP_and_current_hand_sites_selected_absent_cold_anchor",
                    allocation_period_intervals=50, writes_physical_root_pose=False,
                    applies_root_wrench=False, attaches_feet=False, injects_planned_reactions=False)))
        self.manifest = dict(schema="boulder_gpu_learner_v1", dynamics_state_saved=False,
            config=dict(mode="scratch", active_actions=2, actor_mean_bound=2.), contracts=contract,
            curriculum=dict(stage="weight_shift", task_goal="redistribution", qualified_layouts=[layout],
                trained_geometry_ids=[layout["geometry_id"]]))
        self.jobs = {}
        self.supervisor = S(directory=self.directory, get=self.jobs.__getitem__)
        self.producer("bank", "gpu_validate", "validate", {"validated-bank.json": bank})
        self.checkpoint = "checkpoint-0000000001"
        self.a = weights()
        self.restored = learner(self.a)
        self.seal_checkpoint()
        self.c = dict(operation="export", mode="pose_opt", checkpoint_job="train", checkpoint=self.checkpoint,
            bank_job="bank", fixture="symmetric_slope15", layout_id="anchor15")
        self.output = self.directory/"export"
        self.output.mkdir()
        job = dict(id="export", config=self.c, output=str(self.output), state="running")
        self.jobs["export"] = job
        self.checks = []
        self.budget = S(job=job, check=lambda: self.checks.append(True))
        self.loads = []

    def producer(self, identity, mode, operation, files):
        output = self.directory/identity
        output.mkdir(exist_ok=True)
        for name, value in files.items():
            path = output/name
            path.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(value, bytes):
                path.write_bytes(value)
            else:
                path.write_text(json.dumps(value))
        job = dict(id=identity, config=dict(mode=mode, operation=operation), state="succeeded", output=str(output),
            details=dict(files={name: p._sha(output/name) for name in files}))
        self.jobs[identity] = job

    def seal_checkpoint(self):
        state = b"synthetic sealed checkpoint state; fake restore only"
        self.manifest["state_sha256"] = __import__("hashlib").sha256(state).hexdigest()
        evidence = dict(complete=True, BC_attempts=0, teacher_targets=False, imitation=False,
            task_goal="redistribution", contracts=self.manifest["contracts"])
        self.producer("train", "gpu_train", "train", {self.checkpoint+"/state.npz": state,
            self.checkpoint+"/manifest.json": self.manifest, "result.json": evidence})

    def fake_learning(self):
        fake_jax = ModuleType("jax")
        fake_jax.devices = lambda kind: ["cpu"] if kind == "cpu" else self.fail("No GPU device")
        fake_jax.default_device = lambda device: nullcontext()
        fake_g = ModuleType("boulder_v1.gpu_learning")

        def load(path, *, expected_contracts):
            self.loads.append((path, deepcopy(expected_contracts)))
            self.assertEqual(expected_contracts, self.manifest["contracts"])
            return self.restored, S(**self.manifest["config"]), deepcopy(self.manifest)

        fake_g.load_checkpoint = load
        pkg = sys.modules["boulder_v1"]
        pkg.gpu_learning = fake_g
        return {"jax": fake_jax, "boulder_v1.gpu_learning": fake_g}

    def test_export_sealed_proof_named_weights_no_training_or_dynamics(self):
        # Fake JAX boundary only here; all real Native/JAX imports remain denied.
        fake = self.fake_learning()

        def imports(name, *args, **kwargs):
            return IMPORT(name, *args, **kwargs) if name == "jax" else no_engines(name, *args, **kwargs)

        with patch.dict(sys.modules, fake), patch("builtins.__import__", side_effect=imports):
            report = p.export(self.c, self.budget, self.output, self.supervisor)
        self.assertEqual(len(self.loads), 1)
        self.assertGreaterEqual(len(self.checks), 4)
        self.assertEqual(report["optimizer_updates"], 0)
        self.assertEqual(report["physics_intervals"], 0)
        path = self.output/"portable-policy.npz"
        with np.load(path, allow_pickle=False) as archive:
            self.assertEqual(set(archive.files), set(p.ARRAY_SHAPES))
            for key, value in self.a.items():
                np.testing.assert_array_equal(archive[key], value)
        metadata = json.loads(path.with_suffix(".json").read_text())
        self.assertEqual(metadata["frozen_checkpoint"], w._checkpoint(self.c, self.supervisor))
        self.assertIsInstance(metadata["actor_mean_bound"], float)
        self.assertEqual(metadata["contracts"], self.manifest["contracts"])
        infer = p.load_portable(path, report["files"])
        self.assertEqual(infer(np.zeros(635)).shape, (26,))
        with patch.dict(sys.modules, fake), patch("builtins.__import__", side_effect=imports), self.assertRaises(FileExistsError):
            p.export(self.c, self.budget, self.output, self.supervisor)

    def test_preproof_rejections_never_import_learning(self):
        for change in ("seal", "statehash", "controller", "size", "layout", "active", "scratch", "family", "physical",
                "task", "teacher", "bc", "unknown_geometry", "wrong_mode", "job", "result_seal"):
            manifest, jobs = deepcopy(self.manifest), deepcopy(self.jobs)
            c = manifest["contracts"]
            if change == "seal":
                self.jobs["train"]["state"] = "running"
            elif change == "statehash":
                manifest["state_sha256"] = "0"*64
            elif change == "controller":
                c["environment"]["controller"]["id"] = "old_v6"
            elif change == "size":
                c["observation"]["size"] = 459
            elif change == "layout":
                c["observation"]["layout"]["qpos"] = [1, 33]
            elif change == "active":
                manifest["config"]["active_actions"] = 3
            elif change == "scratch":
                manifest["config"]["mode"] = "bc_initialized"
            elif change == "family":
                c["model_abi"]["family"] = "old"
            elif change == "physical":
                c["model_abi"]["physical_parameters"] = dict(p.BASELINE, strength_scale=2.)
            elif change == "task":
                c["environment"]["task_goal"] = "unload"
            elif change == "teacher":
                manifest["teacher_targets"] = True
            elif change == "bc":
                result = self.directory/"train/result.json"
                value = json.loads(result.read_text()) | dict(BC_attempts=1)
                result.write_text(json.dumps(value))
                self.jobs["train"]["details"]["files"]["result.json"] = p._sha(result)
            elif change == "unknown_geometry":
                manifest["curriculum"]["trained_geometry_ids"] = ["unknown"]
            elif change == "wrong_mode":
                self.jobs["train"]["config"]["operation"] = "not_train"
            elif change == "job":
                self.jobs["export"]["state"] = "succeeded"
            else:
                del self.jobs["train"]["details"]["files"]["result.json"]
            checkpoint_manifest = self.directory/"train"/self.checkpoint/"manifest.json"
            checkpoint_manifest.write_text(json.dumps(manifest))
            self.jobs["train"]["details"]["files"][self.checkpoint+"/manifest.json"] = p._sha(checkpoint_manifest)
            with self.subTest(change=change), self.assertRaises((ValueError, KeyError)):
                p.export(self.c, self.budget, self.output, self.supervisor)
            self.assertEqual(self.loads, [])
            self.jobs.clear()
            self.jobs.update(jobs)
            self.seal_checkpoint()

    def test_restored_bc_rejected_before_writing(self):
        fake = self.fake_learning()
        self.restored.bc_samples = 1
        with patch.dict(sys.modules, fake), patch("builtins.__import__", side_effect=lambda name, *a, **kw:
                IMPORT(name, *a, **kw) if name == "jax" else no_engines(name, *a, **kw)):
            with self.assertRaises(ValueError):
                p.export(self.c, self.budget, self.output, self.supervisor)
        self.assertFalse((self.output/"portable-policy.npz").exists())


def source_class(filename, name, methods, namespace, bases=()):
    tree = ast.parse((ROOT/"src/boulder_v1"/filename).read_text())
    original = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    selected = [n for n in original.body if isinstance(n, ast.FunctionDef) and n.name in methods]
    assert {n.name for n in selected} == set(methods)
    node = ast.ClassDef(name=name, bases=[ast.Name(id=b.__name__, ctx=ast.Load()) for b in bases],
        keywords=[], body=selected, decorator_list=[])
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), filename, "exec"), namespace)
    return namespace[name]


class JaxParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if importlib.util.find_spec("jax") is None or importlib.util.find_spec("optax") is None:
            raise unittest.SkipTest("Optional CPU-JAX parity requires the existing GPU venv; nothing is installed")
        os.environ["JAX_PLATFORMS"] = "cpu"
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        import jax
        from jax._src import xla_bridge
        import jax.numpy as jp
        plugins = patch.object(xla_bridge, "discover_pjrt_plugins", return_value=None)
        plugins.start()
        cls.addClassCleanup(plugins.stop)
        if jax.default_backend() != "cpu":
            raise AssertionError("Only CPU arithmetic is permitted")
        cls.jax, cls.jp = jax, jp

    def setUp(self):
        def imports(name, *args, **kwargs):
            if name.split(".")[0] in ("mujoco", "warp", "torch"):
                raise AssertionError("No Native/physics imports: " + name)
            return IMPORT(name, *args, **kwargs)
        self.enterContext(patch("builtins.__import__", side_effect=imports))

    def test_numpy_infer_matches_actual_jax_infer_all_normalization_branches(self):
        g = module("stage2_policy_test_learning", ROOT/"src/boulder_v1/gpu_learning.py")
        for count in (0., 1., 2., 17.):
            with self.subTest(count=count), tempfile.TemporaryDirectory() as directory:
                a = weights(count)
                path = Path(directory)/"portable-policy.npz"
                hashes = PureTests.portable(self, path, a)
                infer = p.load_portable(path, hashes)
                own = learner(a)
                own.stats = g.ObsStats(*(self.jp.asarray(v) for v in (a["stats_count"], a["stats_mean"], a["stats_m2"])))
                own.params = self.jax.tree.map(self.jp.asarray, own.params)
                observations = np.random.default_rng(8).normal(0., 5., (4, 635)).astype(np.float32)
                observations[0, :3] = [-1e5, 0., 1e5]
                expected = np.asarray(g.infer(own, self.jp.asarray(observations),
                    config=g.PPOConfig(mode="scratch", active_actions=2, actor_mean_bound=2.)))
                np.testing.assert_allclose(infer(observations), expected, rtol=2e-6, atol=3e-7)
                np.testing.assert_array_equal(infer(observations)[..., 2:], 0.)

    def test_native_packing_matches_actual_gpu_observe_with_fake_owner(self):
        jp, jax = self.jp, self.jax
        ns = dict(jp=jp, jax=jax)
        base = source_class("gpu_env.py", "GpuClimbingEnv", {"_observe"}, ns)
        owner = source_class("gpu_weight_shift_env.py", "GpuWeightShiftEnv",
            {"_observe", "_geometry_goal", "_support_parts"}, ns, (base,))
        fixture = PureTests()
        with patch.dict(sys.modules, {"boulder_v1": pure_package()}):
            fixture.schema = module("boulder_v1.schema", ROOT/"src/boulder_v1/schema.py")
            geometry = module("boulder_v1.contact_geometry", ROOT/"src/boulder_v1/contact_geometry.py")
            for foot in p.LIMBS[2:]:
                args = fixture.fixture(foot)
                model, data, scene, profile, bank, pose, m, s = args
                expected_native = p.native_observation(*args)
                e = object.__new__(owner)
                e.nworld, e._preparing, e.task, e.task_goal, e.target_ratio = 1, False, "stance", "redistribution", .5
                e.holds, e.dt, e.horizon_ticks = p.HOLDS, .002, 5000
                e.effectors, e.effector_geoms, e.root_body = jp.arange(4), jp.arange(4), 1
                e.hold_sites = jp.array([[4, 5, 6, 7], [4, 5, 6, 7], [4, 9, 6, 11], [4, 9, 6, 11]])
                e.grip_capacity = 850.
                e.quality = jp.array([r.grip_quality for r in scene.contact_regions])
                e.hold_friction = jp.array([r.friction for r in scene.contact_regions])
                e.profile = jp.array([v for k, v in profile.to_dict().items() if k not in ("name", "power_scale")])
                e.gear, e.ranges = jp.array(model.actuator_gear[:, 0]), jp.array(model.jnt_range)
                e.upper_mask = jp.array([any(v in model.joint(i).name for v in ("shoulder", "elbow", "wrist")) for i in range(25)])
                e._bank_qpos, e._rest_observation_spec = jp.array([pose["qpos"]]), bank["reward"]
                e._perturb_active = lambda ticks: (ticks >= 1000) & (ticks < 1050)
                anchors, normals, supports, sizes, shapes = [], [], [], [], []
                for r in scene.contact_regions:
                    g = geometry.canonical_geometry(r)
                    hand = r.half_size is None
                    anchors.append(g.hand_frame.position if hand else g.foot_frame.position)
                    normals.append(r.normal)
                    supports.append(r.normal if hand else g.foot_surface_frame.normal)
                    sizes.append([r.radius]*3 if hand else r.half_size)
                    shapes.append([1., 0.] if hand else [0., 1.])
                for name, value in dict(anchors=anchors, normals=normals, support=supports, sizes=sizes, shapes=shapes).items():
                    setattr(e, "weight_shift_region_"+name, jp.array(value))
                d = S(**{k: jp.asarray(v)[None] for k, v in vars(data).items()})
                d.xmat = d.xmat.reshape(1, 2, 3, 3)
                d.geom_xmat = d.geom_xmat.reshape(1, 8, 3, 3)
                metrics = dict(lateral_command_m=jp.array([s["commands"][0]]), clearance_command_m=jp.zeros(1),
                    controller_cached_feedforward_Nm=jp.array([s["cached_feedforward_Nm"]]),
                    raw_action=jp.array([s["raw_action"]]), mapper_target_reference=jp.array([s["mapper_target_reference"]]),
                    mapper_virtual_root_position=jp.array([s["mapper_virtual_root_position"]]), mapper_valid=jp.array([True]),
                    mapper_valid_fraction=jp.array([.87]), controller_cached_low_Nm=jp.array([s["cached_low_Nm"]]),
                    controller_cached_high_Nm=jp.array([s["cached_high_Nm"]]), controller_low_valid=jp.array([True]),
                    controller_high_valid=jp.array([False]), controller_allocation_last_tick=jp.array([1000]))
                values = dict(obs=jp.zeros((1, 635)), reference=jp.array([s["reference"]]), rate=jp.array([s["rate"]]),
                    previous_action=jp.array([s["previous_action"]]), assigned=jp.array([s["source"]]), goals=jp.array([s["source"]]),
                    source=jp.array([s["source"]]), moving=jp.array([p.LIMBS.index(foot)]), admitted=jp.array([True]),
                    separated=jp.zeros((1, 4), bool), support_ticks=jp.zeros((1, 4), int), ready_ticks=jp.array([201]),
                    ticks=jp.array([1030]), stamina=jp.array([s["stamina"]]), forbidden=jp.zeros((1, 4, 4), bool),
                    release_ticks=jp.zeros((1, 2), int), skill_complete=jp.array([False]), support_fraction=jp.array([.42]),
                    stance=S(start_index=jp.array([0]), metrics=metrics))
                state = namedtuple("FakeState", values)(**values)
                # Independently reduced measurements: values do not come from the
                # Native packer's output, so ordering/reduction errors are exposed.
                force = jp.array([[[0., 23., 0., 0.], [0., 0., 0., 27.]]])
                slip = jp.array([[[0., .003, 0., 0.], [0., 0., 0., .004]]])
                sample = S(foot_force=force, foot_slip=slip,
                    foot_utilization=jp.array([[[0., .12/.9, 0., 0.], [0., 0., 0., .12/.9*12/13]]]),
                    foot_patch=jp.array([[[.8*12/21-.7*6/21+.1*3/21, .7*12/21-.8*6/21+.2*3/21, -1., 12/21, 6/21, 12/21, 6/21, 1.],
                        [.8*13/24-.7*7/24+.1*4/24, .7*13/24-.8*7/24+.2*4/24, -1., 13/24, 7/24, 7/24, 13/24, 1.]]]),
                    contacts=jp.array([[[1, 0, 0, 0], [0, 0, 0, 0], [1, 4, 0, 0], [1, 0, 0, 4]]]),
                    hand_load=jp.array([[np.sqrt(569.), np.sqrt(606.)]]), hand_hold=jp.array([[0, 2]]),
                    hand_active=jp.ones((1, 2)), hand_rows=jp.full((1, 2), 3), bad_contact=jp.array([False]),
                    overflow=jp.array([False]), external_world=jp.array(m["external_world_on_actor_N"])[None],
                    assembled_contacts=jp.array([[1, 0, 5, 5]]))
                actual_gpu = np.asarray(e._observe(state, d, sample).obs)[0]
                np.testing.assert_allclose(expected_native, actual_gpu, rtol=2e-6, atol=3e-7)


if __name__ == "__main__":
    unittest.main()
