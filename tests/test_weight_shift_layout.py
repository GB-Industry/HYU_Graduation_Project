"""Pinned reads, guarded compile/FK, fake forwarding and fake authoring only.

Run with JAX_PLATFORMS=cpu. Native/MJX dynamics, allocation, admission and IK are
blocked throughout. Constructor-forwarding tests stop before any model/device work.
"""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace as S
import unittest
from unittest.mock import Mock, patch
import xml.etree.ElementTree as ET

if os.environ.get("JAX_PLATFORMS") != "cpu":
    raise RuntimeError("Fixed-layout offline tests require JAX_PLATFORMS=cpu")

import jax
from jax._src import xla_bridge
import mujoco
from mujoco import mjx
import numpy as np

from boulder_v1 import gpu_model, weight_shift_layout as layout
from boulder_v1.contact_geometry import Frame, canonical_geometry
from boulder_v1.gpu_env import GpuClimbingEnv
from boulder_v1.gpu_stance_env import GpuStanceEnv, _rest_specs
from boulder_v1.schema import ClimberProfile


class _Forwarded(RuntimeError):
    pass


class WeightShiftLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plugins = patch.object(xla_bridge, "discover_pjrt_plugins", return_value=None)
        cls.plugins.start()
        cls.addClassCleanup(cls.plugins.stop)
        if jax.default_backend() != "cpu":
            raise RuntimeError("No GPU backend is allowed")
        cls.source, cls.source_hash = layout._foundation()

    def setUp(self):
        for module in (mujoco, mujoco._functions):
            for name in ("mj_step", "mj_step1", "mj_step2", "mj_forward", "mj_forwardSkip",
                         "mj_inverse", "mj_inverseSkip", "mj_Euler", "mj_RungeKutta", "mj_implicit"):
                self.enterContext(patch.object(module, name, side_effect=AssertionError("No Native dynamics")))
        for name in ("step", "forward", "put_model", "make_data"):
            self.enterContext(patch.object(mjx, name, side_effect=AssertionError("No MJX physics")))
        for name in ("admit_pose", "solve_whole_body_reference", "reference_frames"):
            self.enterContext(patch.object(layout, name, side_effect=AssertionError("No authoring/optimization")))
        self.enterContext(patch("boulder_v1.support_allocation.allocate_support_forces",
            side_effect=AssertionError("No allocation")))
        self.enterContext(patch("sqlite3.connect", side_effect=AssertionError("No database access")))

    def bank(self, region="anchor15", seed=None):
        metadata = deepcopy(self.source["fixture_metadata"])
        candidate = layout.layout_candidate(metadata["scene"], region, seed=seed)
        if candidate["scene"] != metadata["scene"]:
            tree = ET.fromstring(layout.build_mjcf(layout._scene(candidate["scene"]), ClimberProfile("baseline")))
            tree.find("option").attrib.update(timestep="0.002", iterations="100", tolerance="1e-10")
            metadata["mjcf_xml"] = ET.tostring(tree, encoding="unicode")
        metadata["scene"] = deepcopy(candidate["scene"])
        digest = hashlib.sha256(metadata["mjcf_xml"].encode()).hexdigest()
        metadata["model_xml_sha256"] = digest
        candidate.update(model_sha256=digest, profile_sha256=hashlib.sha256(json.dumps(metadata["profile"],
            sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest())
        return dict(schema="stage1_pose_bank_v1", fixture="symmetric_slope15", model_xml_sha256=digest,
            fixture_metadata=metadata, physical_parameters=deepcopy(metadata["profile"]), layout=candidate,
            controller=dict(reference_velocity_scale=0, action_scale=.25, feedforward_mode="measured",
                allocation_period_intervals=50, nominal_feet_fraction=.8, action_mode="motor_rates"),
            reward=dict(id="rest_v1", upper_scale=.1, all_scale=1.,
                pelvis_goal_z=metadata["layout_goal_pelvis_z"], reach_s=4.),
            starts=[dict(id="layout_nominal", split="train", qpos=metadata["seed_qpos"]),
                    dict(id="layout_heldout", split="heldout", qpos=list(metadata["seed_qpos"]))])

    def fake_author(self, config, *, source=None, reject_ik_calls=(), reject_admission_calls=(), quota=64):
        """Exercise orchestration with inert owners; no compiled model or solver."""
        source = deepcopy(self.source if source is None else source)
        scene = layout._scene(source["fixture_metadata"]["scene"])
        profile = ClimberProfile("baseline")
        seed = np.asarray(source["fixture_metadata"]["seed_qpos"]).copy()
        root = Frame(tuple(seed[:3]), ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)))
        frames = {}
        for limb, hold in scene.start_configuration.items():
            geometry = canonical_geometry(scene.region(hold))
            frame = geometry.hand_frame if limb.is_hand else geometry.foot_frame
            position = np.asarray(frame.position) - [0., 0., 1e-6]
            if limb.is_foot:
                position += np.asarray(frame.rotation) @ [0., .01, 0.]
            frames[limb] = Frame(tuple(position), frame.rotation)
        model = S(joint=lambda name: S(qposadr=[7 + ("waist_yaw", "waist_pitch", "waist_roll").index(name)]))
        budget = S(check=Mock(), actual=dict(optimizer_updates=0), _started_clock=1000.,
            job=dict(runtime_cap_s=1800., quota=dict(optimizer_updates=quota)))
        events, solves, admissions = [], [], []
        def charge(counter):
            self.assertEqual(counter, "optimizer_updates")
            budget.actual[counter] += 1
            events.append("charge")
        budget.charge = charge
        def solve(m, world, person, initial, contacts, **options):
            self.assertIs(m, model)
            self.assertEqual(events[-1], "charge")
            events.append("solve")
            solves.append(options)
            if len(solves) in reject_ik_calls:
                return S(converged=False, reason="Synthetic IK rejection")
            q = np.asarray(initial).copy()
            q[:3] = options["root_target"].position
            q[10] += .01  # Distinguish fake IK from exact nominal seed reuse.
            return S(converged=True, qpos=q)
        def admit(m, world, person, qpos, *, before_optimizer):
            admissions.append(np.asarray(qpos).copy())
            for _ in range(4):
                before_optimizer()
                events.append("prior")
            if len(admissions) in reject_admission_calls:
                error = ValueError("Synthetic startup rejection")
                error.details = [dict(fraction=.9, startup=dict(admissible=False))]
                raise error
            return dict(qpos=list(qpos), contacts={l.value: h for l, h in contacts.items()},
                preload=[0.]*25, stance_feedforward=[0.]*25, role="unoptimized_ppo_start",
                physical_validated=False, rejected_support_priors=[],
                admission=dict(geometry_feasible=True, capture_admitted=True, startup_admissible=True, steps=0))
        contacts = dict(scene.start_configuration)
        with patch.object(layout, "_foundation", return_value=(source, self.source_hash)), \
                patch.object(layout, "make_fixture", return_value=(model, object(), scene, profile, seed, source["fixture_metadata"])), \
                patch.object(layout, "reference_frames", return_value=(root, frames)), \
                patch.object(layout, "solve_whole_body_reference", side_effect=solve), \
                patch.object(layout, "admit_pose", side_effect=admit), \
                patch.object(layout.time, "clock_gettime", return_value=1000.), \
                patch.object(mujoco.MjModel, "from_xml_string", side_effect=AssertionError("No fake-author compilation")), \
                patch.object(mujoco, "MjData", side_effect=AssertionError("No fake-author Native owner")):
            bank = layout.author_bank(config, budget)
        return S(bank=bank, budget=budget, solves=solves, admissions=admissions, events=events,
            root=root, frames=frames, scene=scene, seed=seed)

    def test_foot_placement_candidates_shift_both_cold_shoe_tangents_without_changing_depth(self):
        default = self.fake_author({})
        self.assertEqual(layout.FOOT_TANGENT_OFFSETS_M, (0., -.025, -.04))
        for candidate, offset in enumerate((0., -.025, -.04)):
            with self.subTest(candidate=candidate):
                result = self.fake_author(dict(candidate=candidate))
                bank = result.bank
                self.assertEqual(bank["source_foot_tangent_offset_m"], offset)
                self.assertEqual(bank["fixture_metadata"]["source_foot_tangent_offset_m"], offset)
                self.assertEqual(bank["layout"], default.bank["layout"])
                self.assertEqual(bank["fixture_metadata"]["scene"], self.source["fixture_metadata"]["scene"])
                self.assertEqual(bank["model_xml_sha256"], self.source["model_xml_sha256"])
                self.assertEqual(bank["fixture_metadata"]["mjcf_xml"], self.source["fixture_metadata"]["mjcf_xml"])
                self.assertEqual(len(result.solves), 2 if candidate == 0 else 3)
                self.assertEqual(len(result.admissions), 3)
                self.assertEqual(bank["authoring"]["optimizer_calls"], len(result.solves) + 4*len(result.admissions))
                self.assertEqual(result.budget.actual["optimizer_updates"], bank["authoring"]["optimizer_calls"])
                if candidate == 0:
                    np.testing.assert_array_equal(bank["starts"][0]["qpos"], result.seed)
                    self.assertEqual(bank, default.bank)
                else:
                    self.assertEqual(result.solves[0]["root_target"], result.root)
                    self.assertNotEqual(bank["starts"][0]["qpos"], list(result.seed))
                for solve in result.solves:
                    self.assertEqual(solve["max_iterations"], 64)
                    self.assertEqual(solve["waist_target"], dict(waist_yaw=0., waist_pitch=0., waist_roll=0.))
                    for limb, cold in result.frames.items():
                        shifted = solve["support_frames"][limb]
                        rotation = np.asarray(cold.rotation)
                        expected = np.asarray(cold.position) + (offset*rotation[:, 1] if limb.is_foot else 0.)
                        np.testing.assert_allclose(shifted.position, expected, rtol=0, atol=1e-15)
                        self.assertEqual(shifted.rotation, cold.rotation)
                        if limb.is_foot:
                            geometry = canonical_geometry(result.scene.region(result.scene.start_configuration[limb]))
                            depth = (np.asarray(shifted.position) - geometry.foot_frame.position) @ rotation[:, 2]
                            self.assertAlmostEqual(depth, -1e-6*rotation[2, 2], places=14)
                            self.assertAlmostEqual((np.asarray(shifted.position) - cold.position) @ rotation[:, 1], offset)

    def test_foot_placement_does_not_inherit_physical_or_layout_holdout_qualification(self):
        source = deepcopy(self.source)
        source["physical_qualified"] = True
        source["fixture_metadata"]["physical_validated"] = True
        for start in source["starts"]:
            start["physical_validated"] = True
        bank = self.fake_author(dict(candidate=1), source=source).bank
        self.assertTrue(bank["authoring"]["complete"])
        self.assertFalse(bank["physical_qualified"])
        self.assertFalse(bank["fixture_metadata"]["physical_validated"])
        self.assertEqual(bank["fixture_metadata"]["native_steps"], 0)
        self.assertTrue(bank["layout"]["geometry_only"])
        self.assertFalse(bank["layout"]["physical_qualified"])
        self.assertFalse(any(bank["layout"]["geometric_checks"].values()))
        self.assertEqual(bank["layout"]["geometry_id"], layout.geometry_id(source["fixture_metadata"]["scene"]))
        self.assertEqual(bank["layout"]["partition"], "train")
        self.assertEqual([(s["id"], s["split"]) for s in bank["starts"]],
            [("layout_nominal", "train"), ("layout_offset", "train"), ("layout_heldout", "heldout")])
        for start in bank["starts"]:
            self.assertFalse(start["physical_validated"])
            self.assertEqual(start["role"], "unoptimized_ppo_start")
            self.assertEqual(start["contacts"], source["fixture_metadata"]["scene"]["start_configuration"])

    def test_placement_rejections_and_all_solver_prior_attempts_are_metered(self):
        result = self.fake_author(dict(candidate=1), reject_ik_calls=(2,), reject_admission_calls=(2,))
        self.assertTrue(result.bank["authoring"]["complete"])
        self.assertEqual([r["error"] for r in result.bank["rejected"]],
            ["Synthetic IK rejection", "Synthetic startup rejection"])
        self.assertEqual([r["root_z_offset_m"] for r in result.bank["rejected"]], [.02, .015])
        self.assertEqual(result.bank["rejected"][1]["details"], [dict(fraction=.9, startup=dict(admissible=False))])
        self.assertEqual(result.bank["starts"][1]["root_z_offset_m"], .01)
        self.assertEqual(result.budget.actual["optimizer_updates"], 21)
        self.assertEqual(result.events.count("charge"), result.events.count("solve") + result.events.count("prior"))
        stopped = self.fake_author(dict(candidate=1), quota=4)
        self.assertEqual(stopped.budget.actual["optimizer_updates"], 4)
        self.assertFalse(stopped.bank["authoring"]["complete"])
        self.assertTrue(stopped.bank["rejected"][0]["incomplete"])
        self.assertIn("quota exhausted", stopped.bank["rejected"][0]["error"])

    def test_author_rejects_every_other_candidate_before_source_or_budget_work(self):
        budget = S(check=Mock(side_effect=AssertionError("No invalid authoring budget work")))
        with patch.object(layout, "_foundation", side_effect=AssertionError("No invalid source read")):
            for candidate in (-1, 3, 255, 0., 1., True, False, None, "1", float("nan"), [], {}):
                with self.subTest(candidate=candidate):
                    with self.assertRaisesRegex(ValueError, "candidate must be 0, 1 or 2"):
                        layout.author_bank(dict(candidate=candidate), budget)
        budget.check.assert_not_called()

    def test_foundation_reads_only_the_stage2_pinned_bank_and_authorization(self):
        read_bytes, read_text = Path.read_bytes, Path.read_text
        files = []
        def binary(path):
            files.append(path)
            self.assertEqual(path, layout.SOURCE_BANK)
            return read_bytes(path)
        def text(path, *args, **kwargs):
            files.append(path)
            self.assertIn(path, (layout.AUTH, layout.ROOT / "configs/macro2_stage2_multilayout_contract_v1.json"))
            return read_text(path, *args, **kwargs)
        with patch.object(Path, "read_bytes", binary), patch.object(Path, "read_text", text):
            source, digest = layout._foundation()
        self.assertEqual(digest, "29e7ffa0271a312c541961a762669f7fd356fa5855286da7e96b204b8fa0dab3")
        self.assertEqual(source["fixture_metadata"]["seed_qpos"], source["starts"][0]["qpos"])
        self.assertEqual(set(files), {layout.AUTH, layout.SOURCE_BANK,
            layout.ROOT / "configs/macro2_stage2_multilayout_contract_v1.json"})

    def test_foundation_rejects_changed_bytes_or_missing_current_authorization_pin(self):
        with patch.object(Path, "read_bytes", return_value=b"{}"):
            with self.assertRaisesRegex(ValueError, "source-bank pin"):
                layout._foundation()
        original = Path.read_text
        authority = json.loads(layout.AUTH.read_text())
        del authority["old_account_sha256"][str(layout.SOURCE_BANK)]
        def read(path, *args, **kwargs):
            return json.dumps(authority) if path == layout.AUTH else original(path, *args, **kwargs)
        with patch.object(Path, "read_text", read):
            with self.assertRaisesRegex(ValueError, "source-bank pin"):
                layout._foundation()

    def test_anchor_compiles_exact_foundation_xml_profile_and_nominal_without_rebuilding(self):
        bank = self.bank()
        before = deepcopy(bank)
        with patch.object(layout, "build_mjcf", side_effect=AssertionError("No factory XML regeneration")):
            model, data, scene, profile, seed, metadata = layout.make_fixture(bank)
        self.assertEqual(bank, before)
        self.assertEqual(metadata["mjcf_xml"], self.source["fixture_metadata"]["mjcf_xml"])
        self.assertEqual(metadata["model_xml_sha256"], "dea8aea6a5e42c7c319064d1ca345bbafeb3237f26775b2fd0515ff2cd9f238a")
        self.assertEqual(profile.to_dict(), self.source["physical_parameters"])
        np.testing.assert_array_equal(seed, self.source["starts"][0]["qpos"])
        self.assertEqual((model.nq, model.nv, model.nu, model.neq), (32, 31, 25, 4))
        self.assertEqual((model.opt.timestep, model.opt.iterations, model.opt.tolerance), (.002, 100, 1e-10))
        self.assertEqual(tuple(r.id for r in scene.contact_regions), layout.HOLD_ORDER)
        self.assertEqual(data.time, 0.)
        self.assertFalse(data.eq_active.any())
        self.assertFalse(metadata["physical_validated"])
        self.assertEqual(metadata["native_steps"], 0)

    def test_cold_kinematics_preserve_original_toe_offset_compression_and_heading(self):
        model, data, scene, _, seed, _ = layout.make_fixture(self.bank())
        data.qpos[:] = seed
        mujoco.mj_kinematics(model, data)
        np.testing.assert_array_equal(seed[3:7], self.source["starts"][0]["qpos"][3:7])
        for region in scene.contact_regions:
            geometry = canonical_geometry(region)
            if region.id.endswith("foot"):
                rotation = np.asarray(geometry.foot_frame.rotation)
                expected = np.asarray(geometry.foot_frame.position) + rotation @ [0., .01, 0.]
                np.testing.assert_allclose(data.geom(region.id + "_geom").xmat.reshape(3, 3), rotation, atol=1e-12)
            else:
                expected = np.asarray(geometry.hand_frame.position)
            np.testing.assert_allclose(data.site(region.id + "_site").xpos, expected + [0., 0., -1e-6], atol=1e-12)

    def test_changed_and_randomized_layouts_compile_fixed_candidate_geometry_only(self):
        original_hash = self.source["model_xml_sha256"]
        for region in ("wide_stagger15", "validation_offset15", "test_compact15"):
            for random_seed in (None, 7):
                with self.subTest(region=region, seed=random_seed):
                    bank = self.bank(region, random_seed)
                    model, data, scene, profile, seed, metadata = layout.make_fixture(bank)
                    self.assertNotEqual(bank["model_xml_sha256"], original_hash)
                    self.assertEqual(hashlib.sha256(metadata["mjcf_xml"].encode()).hexdigest(), bank["model_xml_sha256"])
                    self.assertEqual(layout.geometry_id(scene.to_dict()), bank["layout"]["geometry_id"])
                    self.assertTrue(bank["layout"]["geometry_only"])
                    self.assertFalse(bank["layout"]["physical_qualified"])
                    self.assertFalse(any(bank["layout"]["geometric_checks"].values()))
                    self.assertEqual(profile.to_dict(), self.source["physical_parameters"])
                    self.assertEqual(tuple(r.id for r in scene.contact_regions), layout.HOLD_ORDER)
                    data.qpos[:] = seed
                    mujoco.mj_kinematics(model, data)
                    for current, source in zip(scene.contact_regions, self.source["fixture_metadata"]["scene"]["contact_regions"]):
                        np.testing.assert_allclose(data.geom("geom_" + current.id).xpos, current.position, atol=1e-15)
                        np.testing.assert_array_equal(current.normal, source["normal"])
                        self.assertEqual(current.friction, source["friction"])

    def test_factory_owners_seed_scene_and_metadata_do_not_alias_the_bank_or_each_other(self):
        bank = self.bank("wide_stagger15")
        before = deepcopy(bank)
        first = layout.make_fixture(bank)
        first[4][2] += .1
        first[5]["scene"]["contact_regions"][0]["position"][0] += 10.
        first[5]["profile"]["strength_scale"] = 10.
        first[0].opt.timestep = .01
        second = layout.make_fixture(bank)
        self.assertEqual(bank, before)
        self.assertIsNot(first[0], second[0])
        self.assertIsNot(first[1], second[1])
        self.assertIsNot(first[2], second[2])
        np.testing.assert_array_equal(second[4], before["fixture_metadata"]["seed_qpos"])
        self.assertEqual(second[5], before["fixture_metadata"])
        self.assertEqual(second[0].opt.timestep, .002)

    def test_factory_rejects_nonbaseline_profiles_and_mismatched_hashes_before_compile(self):
        bank = self.bank()
        with patch.object(mujoco.MjModel, "from_xml_string", side_effect=AssertionError("No invalid compilation")):
            for profile in ("baseline", ClimberProfile("longer"), ClimberProfile("baseline", grip_capacity=900.)):
                with self.assertRaisesRegex(ValueError, "baseline profile"):
                    layout.make_fixture(bank, profile=profile)
            for key in ("model_xml_sha256", "physical_parameters", "fixture"):
                changed = deepcopy(bank)
                changed[key] = "changed"
                with self.assertRaises(ValueError):
                    layout.make_fixture(changed)
            changed = deepcopy(bank)
            changed["fixture_metadata"]["mjcf_xml"] += " "
            with self.assertRaises(ValueError):
                layout.make_fixture(changed)
        layout.make_fixture(bank, profile=ClimberProfile("baseline"))

    def test_factory_rejects_changed_scene_hold_order_seed_or_layout_binding(self):
        bank = self.bank("wide_stagger15")
        changes = (lambda b: b["fixture_metadata"]["scene"]["contact_regions"].reverse(),
            lambda b: b["layout"].update(model_sha256="a"*64),
            lambda b: b["layout"].update(profile_sha256="a"*64),
            lambda b: b["fixture_metadata"]["scene"]["contact_regions"][0]["position"].__setitem__(0, 99.),
            lambda b: b["fixture_metadata"].update(seed_qpos=[float("nan")]*32),
            lambda b: b["fixture_metadata"].update(seed_qpos=[True]*32))
        with patch.object(mujoco.MjModel, "from_xml_string", side_effect=AssertionError("No invalid compilation")):
            for change in changes:
                changed = deepcopy(bank)
                change(changed)
                with self.assertRaises(ValueError):
                    layout.make_fixture(changed)

    def test_inherited_preparation_accepts_the_declared_controller_and_positive_rest_reward(self):
        bank = self.bank()
        controller, reward = _rest_specs(bank)
        self.assertEqual(controller, dict(reference_velocity_scale=0, action_scale=.25,
            feedforward_mode="measured", allocation_period_intervals=50, nominal_feet_fraction=.8, action_mode="motor_rates"))
        self.assertEqual(reward["id"], "rest_v1")
        self.assertGreater(reward["upper_scale"], 0.)
        self.assertGreater(reward["all_scale"], 0.)

    def test_climbing_model_calls_custom_factory_with_profile_none_and_copies_source_override(self):
        seed = np.asarray(self.source["fixture_metadata"]["seed_qpos"])
        data = S(qpos=seed.copy(), eq_active=np.zeros(4, bool))
        model = S(nq=32, nv=31, nu=25, neq=4, ngeom=8,
            opt=S(timestep=.002, integrator=3, solver=2, cone=0, iterations=100, tolerance=1e-10))
        scene = layout._scene(self.source["fixture_metadata"]["scene"])
        profile = ClimberProfile("baseline")
        factory = Mock(return_value=(model, data, scene, profile, seed, self.source["fixture_metadata"]))
        source = seed.copy(); source[2] += .005
        def capture(m, d, s, p, q, contacts):
            self.assertIsNot(q, source)
            np.testing.assert_array_equal(q, source)
            d.qpos[:] = q
            return None, None
        with patch.object(gpu_model, "initialize_static_reference", side_effect=capture), \
                patch.object(mujoco, "mj_forward") as forward, \
                patch.object(gpu_model, "case_fixture", side_effect=AssertionError("No historical fixture")):
            result = gpu_model.climbing_model(fixture="symmetric_slope15", source_qpos=source, factory=factory)
        factory.assert_called_once_with(profile=None)
        forward.assert_called_once_with(model, data)
        self.assertEqual(result[-1]["fixture"], "symmetric_slope15")
        self.assertEqual(result[-1]["model_xml_sha256"], self.source["model_xml_sha256"])
        np.testing.assert_array_equal(result[-1]["source_qpos"], source)
        self.assertEqual(result[-1]["native_intervals"], 0)

    def test_gpu_constructor_forwards_factory_only_when_supplied(self):
        factory, source = Mock(), self.source["fixture_metadata"]["seed_qpos"]
        with patch("jax.default_backend", return_value="gpu"), \
                patch("boulder_v1.gpu_env.climbing_model", side_effect=_Forwarded) as dispatch:
            with self.assertRaises(_Forwarded):
                GpuClimbingEnv(fixture="symmetric_slope15", source_qpos=source, factory=factory)
            dispatch.assert_called_once_with("baseline", fixture="symmetric_slope15", source_qpos=source, factory=factory)
            dispatch.reset_mock()
            with self.assertRaises(_Forwarded):
                GpuClimbingEnv(fixture="symmetric_slope15", source_qpos=source)
            dispatch.assert_called_once_with("baseline", fixture="symmetric_slope15", source_qpos=source)
            dispatch.reset_mock()
            with self.assertRaises(_Forwarded):
                GpuClimbingEnv()
            dispatch.assert_called_once_with("baseline")

    def test_stance_passes_factory_in_source_options_with_the_selected_split_source(self):
        bank, factory = self.bank(), Mock()
        bank["starts"][1]["qpos"][2] -= .005
        for split, index in (("train", 0), ("heldout", 1)):
            with patch.object(GpuClimbingEnv, "__init__", side_effect=_Forwarded) as parent:
                with self.assertRaises(_Forwarded):
                    GpuStanceEnv(bank=bank, fixture="symmetric_slope15", split=split, factory=factory)
                parent.assert_called_once_with(nworld=32, profile="baseline", task="stance", decimation=10,
                    collision_mode="native", warm_start=False, support_bank=False,
                    fixture="symmetric_slope15", source_qpos=bank["starts"][index]["qpos"], factory=factory)
        factory.assert_not_called()

    def test_invalid_custom_factory_contract_fails_before_device_or_source_work(self):
        factory = Mock(side_effect=AssertionError("No invalid factory call"))
        with patch("jax.default_backend", side_effect=AssertionError("No device discovery")):
            for options in (dict(factory=object(), fixture="symmetric_slope15"), dict(factory=factory),
                    dict(factory=factory, fixture="high_reach"), dict(factory=factory, fixture="symmetric")):
                with self.assertRaises(ValueError):
                    gpu_model.climbing_model(**options)
                with self.assertRaises(ValueError):
                    GpuClimbingEnv(**options)
                with self.assertRaises(ValueError):
                    GpuStanceEnv(bank=self.bank(), **options)
            for constructor in (gpu_model.climbing_model, GpuClimbingEnv):
                with self.assertRaises(ValueError):
                    constructor(profile="longer", fixture="symmetric_slope15", factory=factory)
        factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
