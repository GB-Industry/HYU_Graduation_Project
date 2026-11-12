"""Offline geometry/provenance tests and inert authoring orchestration only.

No Native dynamics, model compilation, GPU discovery, IK, admission, allocation,
or historical supervisor is executed. MJCF generation is pure string construction.
"""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace as S
import unittest
from unittest.mock import Mock, patch
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from boulder_v1 import bilateral_layout as layout, weight_shift_curriculum as old
from boulder_v1.contact_geometry import Frame, canonical_geometry
from boulder_v1.schema import ClimberProfile, Limb


class BilateralLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Authenticated byte reads only; no old supervisor or engine construction.
        cls.source, cls.source_hash = layout._foundation()

    def setUp(self):
        for module in (mujoco, mujoco._functions):
            for name in ("mj_step", "mj_step1", "mj_step2", "mj_forward", "mj_forwardSkip",
                         "mj_inverse", "mj_inverseSkip", "mj_Euler", "mj_RungeKutta", "mj_implicit",
                         "mj_kinematics"):
                self.enterContext(patch.object(module, name, side_effect=AssertionError("No Native work")))
        self.enterContext(patch.object(mujoco.MjModel, "from_xml_string",
            side_effect=AssertionError("No model compilation")))
        self.enterContext(patch.object(mujoco, "MjData", side_effect=AssertionError("No Native owner")))
        for name in ("admit_pose", "solve_whole_body_reference", "reference_frames"):
            self.enterContext(patch.object(layout, name, side_effect=AssertionError("No real authoring")))
        self.enterContext(patch("boulder_v1.support_allocation.allocate_support_forces",
            side_effect=AssertionError("No allocation")))
        self.enterContext(patch("sqlite3.connect", side_effect=AssertionError("No historical SQL")))

    def minimal_scene(self):
        """Stored analytic foundation, without constructing any historical fixture."""
        angle = math.pi/12
        rows = []
        for side, sign in (("left", -1), ("right", 1)):
            for kind, x, y, z, size in (
                    ("hand", .21, -.02, 1.4775491327752097, None),
                    ("foot", .1275, -(.075*math.cos(angle)+.03*math.sin(angle)),
                     .2679340653885804-.03*math.cos(angle), [.06, .075, .03])):
                rows.append(dict(id=side+"_"+kind, source_type="HOLD", position=[sign*x, y, z],
                    normal=[0., -1., 0.] if kind == "hand" else [0., -math.cos(angle), -math.sin(angle)],
                    half_size=size, radius=.02 if kind == "hand" else .06, friction=.9, grip_quality=1.,
                    affordances=["GRASP"] if kind == "hand" else ["STEP"]))
        return dict(scale=1., coordinate_system="world metres", walls=[dict(id="wall",
            center=[0., .05, 1.5], size=[1.15, .05, 1.5], normal=[0., -1., 0.], friction=.9)],
            contact_regions=rows, start_configuration={l: l.lower() for l in old.LIMBS},
            goal_regions=[], metadata={})

    def bank(self, region="anchor15", seed=None, base=None):
        metadata = deepcopy(self.source["fixture_metadata"])
        candidate = layout.layout_candidate(metadata["scene"] if base is None else base, region, seed)
        if candidate["scene"] != self.source["fixture_metadata"]["scene"]:
            metadata["mjcf_xml"] = layout._model_xml(layout._scene(candidate["scene"]), ClimberProfile("baseline"))
        metadata.pop("tread_slope_deg", None)
        metadata.update(layout._geometry_metadata(candidate), scene=deepcopy(candidate["scene"]))
        digest = hashlib.sha256(metadata["mjcf_xml"].encode()).hexdigest()
        metadata["model_xml_sha256"] = digest
        candidate.update(model_sha256=digest, profile_sha256=layout._digest(metadata["profile"]))
        return dict(schema="stage1_pose_bank_v1", fixture=layout.FIXTURE, model_xml_sha256=digest,
            physical_parameters=deepcopy(metadata["profile"]), fixture_metadata=metadata, layout=candidate)

    def fake_author(self, config=None, *, reject_ik=(), reject_admission=(), quota=64,
                    used=0, headroom=1800., source=None, duplicate_poses=False):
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
        model = S(joint=lambda n: S(qposadr=[7 + ("waist_yaw", "waist_pitch", "waist_roll").index(n)]))
        budget = S(check=Mock(), actual=dict(optimizer_updates=used), _started_clock=1000.,
            job=dict(runtime_cap_s=headroom, quota=dict(optimizer_updates=quota)))
        events, solves, admissions = [], [], []

        def charge(counter):
            self.assertEqual(counter, "optimizer_updates")
            budget.actual[counter] += 1
            events.append("charge")

        def solve(owner, world, person, initial, contacts, **options):
            self.assertIs(owner, model)
            self.assertEqual(events[-1], "charge")
            self.assertEqual(contacts, dict(world.start_configuration))
            np.testing.assert_array_equal(initial, seed)
            events.append("solve")
            solves.append(options)
            if len(solves) in reject_ik:
                return S(converged=False, reason="Synthetic IK rejection")
            qpos = np.asarray(initial).copy()
            if not duplicate_poses:
                qpos[:3] = options["root_target"].position
                qpos[10] += .001
            return S(converged=True, qpos=qpos)

        def admit(owner, world, person, qpos, *, before_optimizer):
            self.assertIs(owner, model)
            admissions.append(np.asarray(qpos).copy())
            for _ in range(4):
                before_optimizer()
                events.append("prior")
            if len(admissions) in reject_admission:
                error = ValueError("Synthetic admission rejection")
                error.details = [dict(fraction=.9, startup=dict(admissible=False))]
                raise error
            return dict(qpos=np.asarray(qpos).tolist(),
                contacts={l.value: h for l, h in world.start_configuration.items()},
                preload=[0.]*25, stance_feedforward=[0.]*25, physical_validated=False,
                role="unoptimized_ppo_start", rejected_support_priors=[],
                admission=dict(geometry_feasible=True, capture_admitted=True, startup_admissible=True, steps=0))

        budget.charge = charge
        with patch.object(layout, "_foundation", return_value=(source, self.source_hash)), \
                patch.object(layout.legacy, "make_fixture", return_value=(
                    model, object(), scene, profile, seed, source["fixture_metadata"])), \
                patch.object(layout, "reference_frames", return_value=(root, frames)), \
                patch.object(layout, "solve_whole_body_reference", side_effect=solve), \
                patch.object(layout, "admit_pose", side_effect=admit), \
                patch.object(layout.time, "clock_gettime", return_value=1000.), \
                patch.object(mujoco.MjModel, "from_xml_string", return_value=model):
            bank = layout.author_bank(config or {}, budget)
        return S(bank=bank, budget=budget, solves=solves, admissions=admissions,
            events=events, root=root, frames=frames, scene=scene, seed=seed)

    def test_registry_is_versioned_and_does_not_change_the_old_contract(self):
        rules = layout.contract()
        self.assertEqual(rules["candidate_schema"], "weight_shift_layout_candidate_v2")
        self.assertFalse(rules["execution_authorized"])
        self.assertEqual(rules["authorization"], "configs/macro2_stage2_long_authorization_v1.json")
        self.assertEqual(rules["runs"], "outputs/macro2-stage2-long-v1")
        self.assertIs(layout.geometry_id, old.geometry_id)
        self.assertEqual([r["center"] for r in rules["candidate_regions"]], [
            [1, 1, 0, 0, 0, 0, 0, 0, 1, 1],
            [1.03, 1.05, .004, .008, .002, 1, .5, .5, 1.02, 1.02],
            [.99, .97, -.002, -.008, -.003, -1, -.5, -.5, .99, 1.01],
            [.96, 1.02, .003, .012, .004, 2, .75, 1, 1.03, .98]])
        self.assertEqual(rules["randomization_half_width"], [.002, .004, .0005, .001, .0005, .15, .1, .1, .002, .002])
        self.assertEqual([r["partition"] for r in rules["candidate_regions"]], ["train", "train", "validation", "test"])
        self.assertEqual(len(old.contract()["layout_parameters"]), 5)
        self.assertEqual(old.contract()["candidate_regions"][1]["center"], [1.04, 1.08, .008, .0164, .0058])

    def test_minimal_stored_foundation_and_original_center_floats_have_exact_old_identity(self):
        for base in (self.minimal_scene(), self.source["fixture_metadata"]["scene"]):
            before = deepcopy(base)
            item = layout.layout_candidate(base, "anchor15")
            self.assertEqual(item["scene"], base)
            self.assertEqual(base, before)
            self.assertEqual(item["geometry_id"], "aa028d8dbf4c332dfb3f8bade4bc789320801c3dee7e68029aacdf64bc6537a5")
            self.assertEqual(item["geometry_id"], rules_id := layout.contract()["foundation"]["geometry_id"])
            self.assertEqual(item["parent_geometry_id"], rules_id)
            layout.assert_layout_split([item])
        self.assertEqual(item["scene"]["contact_regions"][0]["position"][1], -.0200000000000001)

    def test_parents_and_random_children_are_unique_reproducible_and_unqualified(self):
        base = self.minimal_scene()
        items = []
        for region in layout.contract()["candidate_regions"]:
            parent = layout.layout_candidate(base, region["id"])
            items.append(parent)
            for seed in range(20):
                item = layout.layout_candidate(base, region["id"], seed)
                self.assertEqual(item, layout.layout_candidate(base, region["id"], seed))
                self.assertEqual(item["parent_geometry_id"], parent["geometry_id"])
                self.assertNotEqual(item["geometry_id"], parent["geometry_id"])
                self.assertTrue(item["geometry_only"])
                self.assertFalse(item["physical_qualified"])
                self.assertFalse(any(item["geometric_checks"].values()))
                self.assertFalse(any(item["stage2_task_qualifications"].values()))
                items.append(item)
        self.assertEqual(len({x["geometry_id"] for x in items}), len(items))
        layout.assert_layout_split(iter(items))

    def test_spans_heights_sizes_normals_and_exact_box_wall_mounts(self):
        base = self.minimal_scene()
        old_scene = layout._scene(base)
        for region in layout.contract()["candidate_regions"]:
            for seed in (None, 3):
                item = layout.layout_candidate(base, region["id"], seed)
                scene, p = layout._scene(item["scene"]), item["parameters"]
                pitch, roll, yaw = map(math.radians, p[5:8])
                rx = np.array(((1, 0, 0), (0, math.cos(pitch), -math.sin(pitch)), (0, math.sin(pitch), math.cos(pitch))))
                ry = np.array(((math.cos(roll), 0, math.sin(roll)), (0, 1, 0), (-math.sin(roll), 0, math.cos(roll))))
                rz = np.array(((math.cos(yaw), -math.sin(yaw), 0), (math.sin(yaw), math.cos(yaw), 0), (0, 0, 1)))
                for limb in Limb:
                    before = old_scene.region(old_scene.start_configuration[limb])
                    after = scene.region(scene.start_configuration[limb])
                    sign = 1 if limb.value.startswith("LEFT") else -1
                    np.testing.assert_allclose(after.normal, (rz if limb.is_hand else ry @ rx) @ before.normal, atol=2e-15)
                    self.assertAlmostEqual(after.position[0], before.position[0]*p[0 if limb.is_hand else 1], places=15)
                    for key in ("id", "source_type", "friction", "affordances", "radius", "grip_quality"):
                        self.assertEqual(getattr(before, key), getattr(after, key))
                    if limb.is_hand:
                        self.assertEqual(after.position[1], before.position[1])
                        self.assertAlmostEqual(after.position[2], before.position[2]+p[2]+sign*p[4]/2, places=15)
                        continue
                    np.testing.assert_allclose(after.half_size, [before.half_size[0]*p[9], before.half_size[1]*p[8], before.half_size[2]], atol=1e-16)
                    old_geometry, new_geometry = canonical_geometry(before), canonical_geometry(after)
                    self.assertAlmostEqual(new_geometry.foot_surface_frame.position[2],
                        old_geometry.foot_surface_frame.position[2]+sign*p[3]/2, places=15)
                    rotation = np.asarray(new_geometry.body_frame.rotation)
                    corners = [np.asarray(after.position) + rotation @ (np.asarray(after.half_size)*[x, y, z])
                               for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
                    self.assertAlmostEqual(max(corner[1] for corner in corners), 0., places=15)
                self.assertEqual(scene.walls, old_scene.walls)
                self.assertEqual(scene.start_configuration, old_scene.start_configuration)

    def test_exact_regeneration_rejects_forged_parameters_parents_seeds_and_subhash_changes(self):
        item = layout.layout_candidate(self.minimal_scene(), "wide_stagger15", 7)
        changes = (
            lambda x: x.update(schema="weight_shift_layout_candidate_v1"),
            lambda x: x.update(partition="test"),
            lambda x: x.update(region_id="test_compact15"),
            lambda x: x.update(randomization_seed=None),
            lambda x: x.update(randomization_seed=True),
            lambda x: x.update(parent_geometry_id="f"*64),
            lambda x: x["parameters"].__setitem__(0, x["parameters"][0]+.0001),
            lambda x: x["parameters"].__setitem__(9, float("nan")),
            lambda x: x.update(parameters=x["parameters"][:-1]),
            lambda x: x.update(source_base_scene_sha256="f"*64),
            lambda x: x["scene"]["contact_regions"][0]["position"].__setitem__(2, x["scene"]["contact_regions"][0]["position"][2]+1e-14),
            lambda x: x["scene"]["contact_regions"][0].update(friction=.91),
            lambda x: x["source_base_scene"]["contact_regions"][0]["position"].__setitem__(0, -.22))
        for change in changes:
            bad = deepcopy(item)
            change(bad)
            with self.subTest(change=change), self.assertRaises(ValueError):
                layout.assert_layout_split([bad])
        bad = deepcopy(item)
        bad["scene"]["contact_regions"][0]["normal"][0] += .001
        bad["geometry_id"] = layout.geometry_id(bad["scene"])
        with self.assertRaisesRegex(ValueError, "Exact scene"):
            layout.assert_layout_split([bad])

    def test_labels_profile_friction_and_mirrors_cannot_fake_holdouts(self):
        scene = self.minimal_scene()
        renamed = deepcopy(scene)
        renamed["metadata"] = dict(profile="different", pose="heldout")
        for row in renamed["contact_regions"]:
            row["friction"] = .8
            original = row["id"]
            row["id"] = "renamed_"+original
            for limb in renamed["start_configuration"]:
                if renamed["start_configuration"][limb] == original:
                    renamed["start_configuration"][limb] = row["id"]
        self.assertEqual(layout.geometry_id(scene), layout.geometry_id(renamed))
        self.assertEqual(layout._mirror_id(scene), layout.geometry_id(scene))
        train = layout.layout_candidate(scene, "wide_stagger15")
        test = layout.layout_candidate(scene, "test_compact15")
        test.update(scene=deepcopy(train["scene"]), geometry_id=train["geometry_id"])
        with self.assertRaises(ValueError):
            layout.assert_layout_split([train, test])
        for row in test["scene"]["contact_regions"]:
            row["position"][0] *= -1
            row["normal"][0] *= -1
        starts = test["scene"]["start_configuration"]
        for kind in ("HAND", "FOOT"):
            starts["LEFT_"+kind], starts["RIGHT_"+kind] = starts["RIGHT_"+kind], starts["LEFT_"+kind]
        test["geometry_id"] = layout.geometry_id(test["scene"])
        self.assertEqual(test["geometry_id"], layout._mirror_id(train["scene"]))
        with self.assertRaises(ValueError):
            layout.assert_layout_split([train, test])

    def test_registry_overlap_and_reflected_region_overlap_fail_closed(self):
        rules = layout.contract()
        rules["candidate_regions"][2]["center"] = list(rules["candidate_regions"][1]["center"])
        with patch.object(layout, "contract", return_value=rules), self.assertRaisesRegex(ValueError, "overlap"):
            layout.assert_layout_split([])
        for i in (3, 4, 6, 7):
            rules["candidate_regions"][2]["center"][i] *= -1
        with patch.object(layout, "contract", return_value=rules), self.assertRaisesRegex(ValueError, "mirror"):
            layout.assert_layout_split([])

    def test_invalid_seed_region_and_nonfoundation_geometry_are_rejected(self):
        for seed in (True, False, 1., "1", [], float("nan")):
            with self.subTest(seed=seed), self.assertRaisesRegex(ValueError, "integer layout seed"):
                layout.layout_candidate(self.minimal_scene(), "anchor15", seed)
        with self.assertRaisesRegex(ValueError, "Unknown"):
            layout.layout_candidate(self.minimal_scene(), "undeclared")
        base = self.minimal_scene()
        base["contact_regions"][0]["position"][0] += .01
        with self.assertRaisesRegex(ValueError, "foundation"):
            layout.layout_candidate(base, "anchor15")

    def test_foundation_only_reads_new_authorization_contract_and_pinned_bank_bytes(self):
        text, binary = Path.read_text, Path.read_bytes
        reads = []

        def read_text(path, *args, **kwargs):
            self.assertIn(path, (layout.AUTH, layout.CONTRACT))
            reads.append(path)
            return text(path, *args, **kwargs)

        def read_bytes(path):
            self.assertEqual(path, layout.SOURCE_BANK)
            reads.append(path)
            return binary(path)

        with patch.object(Path, "read_text", read_text), patch.object(Path, "read_bytes", read_bytes):
            source, digest = layout._foundation()
        self.assertEqual(set(reads), {layout.AUTH, layout.CONTRACT, layout.SOURCE_BANK})
        self.assertEqual(digest, self.source_hash)
        self.assertEqual(source["fixture_metadata"]["seed_qpos"][2], .8039330653885804)
        self.assertEqual(source["model_xml_sha256"], layout.contract()["foundation"]["model_xml_sha256"])

    def test_foundation_rejects_changed_bytes_or_either_missing_new_pin(self):
        with patch.object(Path, "read_bytes", return_value=b"{}"), self.assertRaisesRegex(ValueError, "source-bank pin"):
            layout._foundation()
        original = Path.read_text
        for path in (layout.SOURCE_BANK, layout.SOURCE_BANK.with_name("model.xml")):
            authority = json.loads(original(layout.AUTH))
            del authority["old_account_sha256"][str(path)]
            with patch.object(Path, "read_text", lambda p: json.dumps(authority) if p == layout.AUTH else original(p)):
                with self.assertRaises(ValueError):
                    layout._foundation()

    def test_fixture_checks_v2_then_delegates_only_a_detached_bank_without_layout(self):
        bank = self.bank("wide_stagger15", 7)
        before = deepcopy(bank)
        marker = object()

        def factory(detached, profile=None):
            self.assertNotIn("layout", detached)
            self.assertEqual(detached, {k: v for k, v in before.items() if k != "layout"})
            detached["fixture_metadata"]["scene"]["contact_regions"][0]["position"][0] = 99.
            return marker

        with patch.object(layout.legacy, "make_fixture", side_effect=factory) as dispatch, \
                patch.object(layout.legacy, "assert_layout_split", side_effect=AssertionError("No legacy V1 validation")):
            self.assertIs(layout.make_fixture(bank), marker)
        dispatch.assert_called_once()
        self.assertEqual(bank, before)

    def test_fixture_anchor_preserves_exact_xml_and_legacy_constructor_ownership(self):
        bank = self.bank()
        before = deepcopy(bank)
        with patch.object(layout, "build_mjcf", side_effect=AssertionError("No anchor rebuild")), \
                patch.object(mujoco.MjModel, "from_xml_string", side_effect=lambda xml: S(xml=xml)), \
                patch.object(mujoco, "MjData", side_effect=lambda model: S(model=model)):
            first, second = layout.make_fixture(bank), layout.make_fixture(bank, ClimberProfile("baseline"))
        self.assertEqual(first[0].xml, self.source["fixture_metadata"]["mjcf_xml"])
        self.assertIsNot(first[0], second[0])
        self.assertIsNot(first[1], second[1])
        np.testing.assert_array_equal(first[4], self.source["fixture_metadata"]["seed_qpos"])
        first[4][2] += .1
        first[5]["scene"]["contact_regions"][0]["position"][0] = 99.
        self.assertEqual(bank, before)
        self.assertEqual(second[5], before["fixture_metadata"])

    def test_fixture_rejects_scene_profile_xml_and_metadata_forgery_before_construction(self):
        bank = self.bank("test_compact15")
        changes = (
            lambda b: b.update(schema="wrong"),
            lambda b: b.update(fixture="symmetric"),
            lambda b: b.update(model_xml_sha256="a"*64),
            lambda b: b["layout"].update(profile_sha256="a"*64),
            lambda b: b["layout"].update(model_sha256="a"*64),
            lambda b: b["physical_parameters"].update(grip_capacity=900.),
            lambda b: b["fixture_metadata"]["profile"].update(rom_scale=1.1),
            lambda b: b["fixture_metadata"].update(base_fixture="different"),
            lambda b: b["fixture_metadata"]["actual_normals"]["left_foot"].__setitem__(0, 1.),
            lambda b: b["fixture_metadata"]["tread_degrees"]["left_foot"].update(inclination_deg=15.),
            lambda b: b["fixture_metadata"]["scene"]["contact_regions"].reverse(),
            lambda b: b["fixture_metadata"].update(seed_qpos=[float("nan")]*32),
            lambda b: b["fixture_metadata"].update(seed_qpos=[True]*32))
        # The real legacy validation is allowed, but its model construction is blocked.
        for change in changes:
            changed = deepcopy(bank)
            change(changed)
            with self.subTest(change=change), self.assertRaises(ValueError):
                layout.make_fixture(changed)
        for profile in ("baseline", ClimberProfile("longer"), ClimberProfile("baseline", strength_scale=2.)):
            with self.assertRaisesRegex(ValueError, "baseline profile"):
                layout.make_fixture(bank, profile)
        # Re-hashing a modified rig cannot bypass exact XML regeneration.
        for addition in (" ", " actuator alteration"):
            changed = deepcopy(bank)
            changed["fixture_metadata"]["mjcf_xml"] += addition
            digest = hashlib.sha256(changed["fixture_metadata"]["mjcf_xml"].encode()).hexdigest()
            changed["model_xml_sha256"] = changed["fixture_metadata"]["model_xml_sha256"] = digest
            changed["layout"]["model_sha256"] = digest
            with patch.object(layout.legacy, "make_fixture", side_effect=AssertionError("No invalid delegation")), \
                    self.assertRaisesRegex(ValueError, "exact scene/model/profile"):
                layout.make_fixture(changed)

    def test_fixture_binds_the_full_source_base_not_only_rounded_geometry(self):
        for field, value in (("friction", .8), ("grip_quality", .9)):
            base = deepcopy(self.source["fixture_metadata"]["scene"])
            base["contact_regions"][0][field] = value
            self.assertEqual(layout.geometry_id(base), layout.contract()["foundation"]["geometry_id"])
            bank = self.bank("wide_stagger15", base=base)
            layout.assert_layout_split([bank["layout"]])
            with self.assertRaisesRegex(ValueError, "source-base scene"):
                layout.make_fixture(bank)

    def test_generated_xml_changes_only_world_geometry_and_derived_grasp_anchors(self):
        base = layout._scene(self.source["fixture_metadata"]["scene"])
        before = ET.fromstring(layout._model_xml(base, ClimberProfile("baseline")))
        item = layout.layout_candidate(base.to_dict(), "wide_stagger15", 9)
        after = ET.fromstring(layout._model_xml(layout._scene(item["scene"]), ClimberProfile("baseline")))
        for tree in (before, after):
            self.assertEqual(tree.find("option").get("timestep"), "0.002")
            self.assertEqual(tree.find("option").get("iterations"), "100")
            self.assertEqual(tree.find("option").get("tolerance"), "1e-10")
            world = tree.find("worldbody")
            for node in list(world):
                if node.get("name", "").startswith("contact_"):
                    world.remove(node)
            # Hand equality world anchors are derived geometry, never new foot attachments.
            for node in tree.find("equality"):
                self.assertFalse("foot" in node.get("name", ""))
                node.attrib.pop("anchor", None)
        self.assertEqual(ET.tostring(before), ET.tostring(after))

    def test_author_anchor_keeps_original_nominal_and_meters_every_independent_admission(self):
        result = self.fake_author()
        bank = result.bank
        self.assertTrue(bank["authoring"]["complete"])
        np.testing.assert_array_equal(bank["starts"][0]["qpos"], result.seed)
        self.assertEqual(bank["fixture_metadata"]["mjcf_xml"], self.source["fixture_metadata"]["mjcf_xml"])
        self.assertEqual(bank["model_xml_sha256"], self.source["model_xml_sha256"])
        self.assertEqual([(s["split"], s["root_z_offset_m"]) for s in bank["starts"]],
            [("train", 0), ("train", .02), ("heldout", .03)])
        self.assertEqual(len(result.admissions), 3)
        self.assertEqual(len(result.solves), 2)
        self.assertEqual(bank["authoring"]["optimizer_calls"], 14)
        self.assertEqual(result.budget.actual["optimizer_updates"], 14)
        for solve in result.solves:
            self.assertEqual(solve["waist_target"], dict(waist_yaw=0., waist_pitch=0., waist_roll=0.))
            self.assertEqual(solve["support_frames"], result.frames)
            self.assertEqual(solve["max_iterations"], 64)
            self.assertEqual(solve["tolerance"], 1e-6)
        self.assertEqual(bank["layout"]["geometry_id"], layout.geometry_id(self.source["fixture_metadata"]["scene"]))

    def test_author_maps_cold_end_positions_and_full_shoe_rotations_not_just_hold_translations(self):
        for region, seed in (("wide_stagger15", None), ("validation_offset15", 7), ("anchor15", 4)):
            result = self.fake_author(dict(layout_id=region, layout_seed=seed, seed=12345))
            bank = result.bank
            self.assertTrue(bank["authoring"]["complete"])
            self.assertEqual(len(result.solves), 3)
            self.assertEqual(bank["authoring"]["optimizer_calls"], 15)
            scene = layout._scene(bank["layout"]["scene"])
            for solve in result.solves:
                for limb, cold in result.frames.items():
                    old_geometry = canonical_geometry(result.scene.region(result.scene.start_configuration[limb]))
                    new_geometry = canonical_geometry(scene.region(scene.start_configuration[limb]))
                    old_frame = old_geometry.hand_frame if limb.is_hand else old_geometry.foot_frame
                    new_frame = new_geometry.hand_frame if limb.is_hand else new_geometry.foot_frame
                    mapped = solve["support_frames"][limb]
                    np.testing.assert_allclose(np.asarray(new_frame.rotation).T @ (np.asarray(mapped.position)-new_frame.position),
                        np.asarray(old_frame.rotation).T @ (np.asarray(cold.position)-old_frame.position), atol=5e-16)
                    transform = np.asarray(new_frame.rotation) @ np.asarray(old_frame.rotation).T
                    np.testing.assert_allclose(mapped.rotation, transform @ cold.rotation, atol=1e-15)
                    if limb.is_foot:
                        self.assertGreater(np.linalg.norm(np.asarray(mapped.rotation)-cold.rotation), 1e-5)
            self.assertEqual(result.solves[0]["root_target"], result.root)
            self.assertEqual(bank["fixture_metadata"]["base_fixture"], "symmetric_slope15")
            self.assertNotIn("tread_slope_deg", bank["fixture_metadata"])
            self.assertNotEqual(bank["fixture_metadata"]["tread_degrees"]["left_foot"]["inclination_deg"], 15.)
        other_policy_seed = self.fake_author(dict(layout_id="wide_stagger15", seed=999)).bank
        self.assertEqual(other_policy_seed["layout"], self.fake_author(dict(layout_id="wide_stagger15", seed=1)).bank["layout"])

    def test_author_failed_ik_and_all_four_rejected_admission_priors_are_metered(self):
        result = self.fake_author(dict(layout_id="wide_stagger15"), reject_ik=(2,), reject_admission=(2,))
        bank = result.bank
        self.assertTrue(bank["authoring"]["complete"])
        self.assertEqual([r["root_z_offset_m"] for r in bank["rejected"]], [.02, .04])
        self.assertEqual(bank["starts"][1]["root_z_offset_m"], .05)
        self.assertEqual(bank["rejected"][1]["details"], [dict(fraction=.9, startup=dict(admissible=False))])
        self.assertEqual(bank["authoring"]["optimizer_calls"], 21)
        self.assertEqual(result.events.count("charge"), result.events.count("solve")+result.events.count("prior"))

    def test_author_heldout_fallbacks_and_duplicate_poses_are_not_new_layouts(self):
        result = self.fake_author(reject_ik=(2, 3))
        self.assertTrue(result.bank["authoring"]["complete"])
        self.assertEqual(result.bank["starts"][-1]["root_z_offset_m"], .05)
        duplicates = self.fake_author(duplicate_poses=True)
        self.assertFalse(duplicates.bank["authoring"]["complete"])
        self.assertEqual(len(duplicates.bank["starts"]), 1)
        self.assertTrue(all("duplicates" in r["error"] for r in duplicates.bank["rejected"]))
        self.assertEqual(duplicates.bank["layout"], result.bank["layout"])

    def test_author_reserves_90_seconds_and_never_exceeds_quota_or_64_calls(self):
        for options, expected_calls in ((dict(quota=4), 4), (dict(used=61, quota=100), 3),
                                        (dict(headroom=90.), 0), (dict(headroom=89.), 0)):
            result = self.fake_author(**options)
            self.assertFalse(result.bank["authoring"]["complete"])
            self.assertEqual(result.bank["authoring"]["optimizer_calls"], expected_calls)
            self.assertTrue(result.bank["rejected"][-1]["incomplete"])
            self.assertEqual(result.budget.actual["optimizer_updates"], options.get("used", 0)+expected_calls)
        self.assertTrue(self.fake_author(headroom=90.001).bank["authoring"]["complete"])
        child = self.fake_author(dict(layout_id="wide_stagger15"), quota=4)
        self.assertEqual(child.bank["starts"], [])
        self.assertEqual(child.bank["authoring"]["optimizer_calls"], 4)

    def test_author_does_not_inherit_any_physical_or_task_qualification(self):
        source = deepcopy(self.source)
        source["physical_qualified"] = True
        source["fixture_metadata"].update(physical_validated=True, mjx_validated=True, native_steps=999)
        for start in source["starts"]:
            start["physical_validated"] = True
        bank = self.fake_author(source=source).bank
        self.assertFalse(bank["physical_qualified"])
        self.assertFalse(bank["fixture_metadata"]["physical_validated"])
        self.assertFalse(bank["fixture_metadata"]["mjx_validated"])
        self.assertEqual(bank["fixture_metadata"]["native_steps"], 0)
        self.assertFalse(any(bank["stage2_task_qualifications"].values()))
        self.assertFalse(any(bank["layout"]["geometric_checks"].values()))
        for start in bank["starts"]:
            self.assertFalse(start["physical_validated"])
            self.assertEqual(start["role"], "unoptimized_ppo_start")
            self.assertEqual(start["contacts"], source["fixture_metadata"]["scene"]["start_configuration"])
            self.assertEqual(start["admission"], dict(geometry_feasible=True, capture_admitted=True, startup_admissible=True, steps=0))

    def test_author_bank_satisfies_host_only_stage1_schema_and_rest_preparation_contract(self):
        from boulder_v1.gpu_stance_env import _rest_specs, validate_pose_bank
        bank = self.fake_author().bank
        with patch("jax.default_backend", side_effect=AssertionError("No device discovery")):
            controller, reward = _rest_specs(bank)
            checked, selected = validate_pose_bank(bank, model_xml_sha256=bank["model_xml_sha256"],
                ranges=np.tile([-math.pi, math.pi], (25, 1)), hold_ids=layout.HOLD_ORDER,
                affordances=np.ones((4, 4), bool), physical_parameters=ClimberProfile("baseline").to_dict(),
                gear=np.ones(25)*100., split="all", fixture=layout.FIXTURE)
        self.assertEqual(len(selected), 3)
        self.assertEqual(checked, bank)
        self.assertEqual(controller, dict(reference_velocity_scale=0, action_scale=.25, feedforward_mode="measured",
            allocation_period_intervals=50, nominal_feet_fraction=.8, action_mode="motor_rates"))
        self.assertEqual(reward["id"], "rest_v1")
        self.assertEqual(bank["reward"]["pelvis_goal_z"], self.source["fixture_metadata"]["layout_goal_pelvis_z"])
        self.assertEqual(bank["source_bank_sha256"], self.source_hash)

    def test_fake_authored_banks_round_trip_through_v2_checks_and_json_path_api(self):
        for region, seed in (("anchor15", None), ("wide_stagger15", 4),
                             ("validation_offset15", None), ("test_compact15", 7)):
            bank = self.fake_author(dict(layout_id=region, layout_seed=seed)).bank
            before = deepcopy(bank)
            path = layout.ROOT / "outputs/unused-offline-bank.json"
            original_read = Path.read_text

            def read(p, *args, **kwargs):
                return json.dumps(bank) if p == path else original_read(p, *args, **kwargs)

            with patch.object(Path, "read_text", read), \
                    patch.object(mujoco.MjModel, "from_xml_string", side_effect=lambda xml: S(xml=xml)), \
                    patch.object(mujoco, "MjData", side_effect=lambda model: S(model=model)):
                first = layout.make_fixture(path)
                second = layout.make_fixture(str(path))
            self.assertEqual(first[0].xml, before["fixture_metadata"]["mjcf_xml"])
            self.assertIsNot(first[0], second[0])
            self.assertIsNot(first[1], second[1])
            self.assertEqual(layout.geometry_id(first[2].to_dict()), bank["layout"]["geometry_id"])
            self.assertEqual(first[3].to_dict(), before["physical_parameters"])
            np.testing.assert_array_equal(first[4], before["fixture_metadata"]["seed_qpos"])
            first[5]["actual_normals"]["left_foot"][0] += .1
            self.assertEqual(second[5], before["fixture_metadata"])
            self.assertEqual(bank, before)

    def test_author_hard_bounds_override_looser_contract_values_and_honor_stricter_ones(self):
        rules = layout.contract()
        rules["authoring"].update(optimizer_invocation_cap=100, headroom_reserve_s=1.)
        with patch.object(layout, "contract", return_value=rules):
            stopped = self.fake_author(used=61, quota=100)
            self.assertEqual(stopped.bank["authoring"]["invocation_cap"], 64)
            self.assertEqual(stopped.bank["authoring"]["headroom_reserve_s"], 90.)
            self.assertEqual(stopped.bank["authoring"]["optimizer_calls"], 3)
            self.assertEqual(self.fake_author(headroom=90.).bank["authoring"]["optimizer_calls"], 0)
        rules["authoring"].update(optimizer_invocation_cap=3, headroom_reserve_s=120.)
        with patch.object(layout, "contract", return_value=rules):
            self.assertEqual(self.fake_author().bank["authoring"]["optimizer_calls"], 3)
            self.assertEqual(self.fake_author(headroom=120.).bank["authoring"]["optimizer_calls"], 0)

    def test_invalid_author_fixture_or_pose_candidate_is_rejected_before_budget_or_source(self):
        budget = S(check=Mock(side_effect=AssertionError("No invalid author budget")))
        with patch.object(layout, "_foundation", side_effect=AssertionError("No invalid source read")):
            for config in (dict(fixture="symmetric"), dict(candidate=1), dict(candidate=True), dict(candidate=0.)):
                with self.subTest(config=config), self.assertRaises(ValueError):
                    layout.author_bank(config, budget)
        budget.check.assert_not_called()


if __name__ == "__main__":
    unittest.main()
