"""Pure geometry/XML strings and inert model/optimizer orchestration only."""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace as S
import unittest
from unittest.mock import Mock, patch
import xml.etree.ElementTree as ET

import numpy as np

from boulder_v1 import contact_task_layout as layout
from boulder_v1.contact_geometry import Frame, canonical_geometry
from boulder_v1.contact_task import LIMBS, bind_task, task_arrays, task_satisfied
from boulder_v1.schema import ClimberProfile


def source_fixture():
    """Stored analytic compact source, not an engine-created fixture or rollout."""
    rows = []
    for side, sign in (("left", -1), ("right", 1)):
        for kind in ("hand", "foot"):
            hand = kind == "hand"
            rows.append(dict(id=side + "_" + kind, source_type="HOLD",
                position=[sign * (.21 if hand else .1275), -.0200000000000001 if hand else -.08020900832475575,
                    1.4775491327752097 if hand else .2389562905999085],
                normal=[0., -1., 0.] if hand else [0., -.9659258262890684, -.2588190451025208],
                friction=.9, affordances=["GRASP" if hand else "STEP"], radius=.02 if hand else .06,
                half_size=None if hand else [.06, .075, .03], grip_quality=1.))
    scene = dict(coordinate_system="right-handed: x lateral, y into wall, z up; metres", scale=1.,
        walls=[dict(id="resting_wall", center=[0., .05, 1.5], size=[1.15, .05, 1.5], normal=[0., -1., 0.], friction=.9)],
        contact_regions=rows, start_configuration={l: l.lower() for l in LIMBS}, goal_regions=[],
        metadata=dict(campaign_fixture="symmetric_slope15", layout_id="resting_symmetric_v1",
            scope="Geometry only; forces and effort unmeasured"))
    profile = ClimberProfile("baseline").to_dict()
    xml = layout._model_xml(layout._scene(scene), ClimberProfile(**profile))
    digest = hashlib.sha256(xml.encode()).hexdigest()
    seed = [0.] * 32
    seed[1], seed[2], seed[3] = -.597647056214388, .8039330653885804, 1.
    metadata = dict(fixture=layout.FIXTURE, scene=scene, profile=profile, mjcf_xml=xml,
        model_xml_sha256=digest, seed_qpos=seed)
    return dict(schema="stage1_pose_bank_v1", fixture=layout.FIXTURE, fixture_metadata=metadata,
        physical_parameters=profile, model_xml_sha256=digest,
        starts=[dict(id=layout.FIXTURE + "_nominal", qpos=list(seed))])


class ContactTaskLayoutTests(unittest.TestCase):
    def setUp(self):
        self.source = source_fixture()
        self.source_hash = layout.contract()["foundation"]["source_bank_sha256"]
        self.enterContext(patch.object(layout, "_backend", side_effect=AssertionError("No real engine/optimizer")))

    def fake_author(self, config=None, *, quota=64, used=0, headroom=1800., reject_solve=(), reject_admit=(), duplicate=False,
                    foot_yaw=0.):
        source = deepcopy(self.source)
        scene = layout._scene(source["fixture_metadata"]["scene"])
        seed = np.asarray(source["fixture_metadata"]["seed_qpos"])
        root = Frame(tuple(seed[:3]), ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)))
        frames = {}
        for limb, hold in scene.start_configuration.items():
            g = canonical_geometry(scene.region(hold))
            frame = g.hand_frame if limb.is_hand else g.foot_frame
            point = np.asarray(frame.position) - [0., 0., 1e-6]
            rotation = np.asarray(frame.rotation)
            if limb.is_foot:
                c, s = math.cos(foot_yaw), math.sin(foot_yaw)
                rotation = rotation @ np.asarray(((c, -s, 0.), (s, c, 0.), (0., 0., 1.)))
                point += rotation @ [0., .01, 0.]
            frames[limb] = Frame(tuple(point), tuple(map(tuple, rotation)))
        models, solves, admissions, events = [], [], [], []
        budget = S(check=Mock(), actual=dict(optimizer_updates=used), _started_clock=1000.,
            job=dict(runtime_cap_s=headroom, quota=dict(optimizer_updates=quota)))

        def charge(key):
            self.assertEqual(key, "optimizer_updates")
            budget.actual[key] += 1
            events.append("charge")

        def model(xml):
            owner = S(xml=xml, joint=lambda name: S(qposadr=[7 + ("waist_yaw", "waist_pitch", "waist_roll").index(name)]))
            models.append(owner)
            return owner

        def solve(owner, world, person, initial, contacts, **options):
            self.assertIs(owner, models[1])
            self.assertEqual(events[-1], "charge")
            self.assertEqual(contacts, dict(world.start_configuration))
            np.testing.assert_array_equal(initial, seed)
            events.append("solve")
            solves.append(options)
            if len(solves) in reject_solve:
                return S(converged=False, reason="Fake IK rejection")
            pose = initial.copy()
            if not duplicate:
                pose[:3] = options["root_target"].position
                pose[10] += .001
            return S(converged=True, qpos=pose)

        def admit(owner, world, person, qpos, *, before_optimizer):
            self.assertIs(owner, models[1])
            self.assertEqual(events[-1], "charge")
            events.append("admit")
            admissions.append(np.asarray(qpos).copy())
            for _ in range(4):
                before_optimizer()
                self.assertEqual(events[-1], "charge")
                events.append("prior")
            if len(admissions) in reject_admit:
                error = ValueError("Fake admission rejection")
                error.details = [dict(prior="rejected")]
                raise error
            return dict(qpos=np.asarray(qpos).tolist(), preload=[0.] * 25, stance_feedforward=[0.] * 25,
                contacts={l.value: h for l, h in world.start_configuration.items()},
                admission=dict(geometry_feasible=True, capture_admitted=True, startup_admissible=True, steps=0),
                physical_validated=False)

        budget.charge = charge
        backend = S(model=model, data=lambda owner: S(model=owner), reference_frames=Mock(return_value=(root, frames)),
            solve=solve, admit_pose=admit)
        with patch.object(layout, "_foundation", return_value=(source, self.source_hash)), \
                patch.object(layout, "_backend", return_value=backend), \
                patch.object(layout.time, "clock_gettime", return_value=1000.):
            bank = layout.author_bank(config or {}, budget)
        return S(bank=bank, budget=budget, solves=solves, admissions=admissions, events=events,
            models=models, root=root, frames=frames, scene=scene, seed=seed)

    def factory(self, bank, profile=None):
        backend = S(model=Mock(side_effect=lambda xml: S(xml=xml)), data=Mock(side_effect=lambda model: S(model=model)))
        with patch.object(layout, "_foundation", return_value=(deepcopy(self.source), self.source_hash)), \
                patch.object(layout, "_backend", return_value=backend):
            result = layout.make_fixture(bank, profile)
        return result, backend

    def test_contract_has_fixed_eight_hold_abi_pending_activation_and_explicit_tasks(self):
        rules = layout.contract()
        self.assertEqual(rules["bank_schema"], "contact_task_bank_v1")
        self.assertFalse(rules["execution_authorized"])
        self.assertEqual(rules["activation_owner"], "main")
        self.assertEqual(rules["hold_count"], 8)
        self.assertEqual(rules["foundation"]["source_bank_sha256"], "29e7ffa0271a312c541961a762669f7fd356fa5855286da7e96b204b8fa0dab3")
        self.assertEqual([t["id"] for t in rules["tasks"]], ["A_rest", "B_hand", "C_foot", "D_asym"])
        self.assertEqual([r["partition"] for r in rules["layouts"]], ["train", "train", "train", "validation", "test"])
        self.assertEqual(rules["controller"], dict(action_scale=.25, reference_velocity_scale=0,
            allocation_period_intervals=50, nominal_feet_fraction=.8))
        self.assertEqual(layout.geometry_id(self.source["fixture_metadata"]["scene"]), rules["foundation"]["geometry_id"])
        rest = next(t for t in rules["tasks"] if t["operation"] == "rest")
        self.assertEqual(rest["root_region"]["center_m3"], self.source["fixture_metadata"]["seed_qpos"][:3])
        self.assertEqual(rest["root_region"]["half_size_m3"], [.05, .06, .012])
        self.assertIn("maintenance only", rules["root_goal_scope"])

    def test_anchor_source_four_preserved_exactly_and_four_targets_are_actual_distinct_regions(self):
        base = self.source["fixture_metadata"]["scene"]
        before = deepcopy(base)
        candidate = layout.layout_candidate(base)
        self.assertEqual(candidate["scene"]["contact_regions"][:4], base["contact_regions"])
        self.assertEqual(base, before)
        self.assertEqual(tuple(r["id"] for r in candidate["scene"]["contact_regions"]), layout.HOLD_ORDER)
        scene = layout._scene(candidate["scene"])
        for limb in scene.start_configuration:
            source = scene.region(scene.start_configuration[limb])
            target = scene.region(layout.TARGETS[limb.value])
            self.assertNotEqual(source.id, target.id)
            self.assertNotEqual(source.position, target.position)
            self.assertEqual(source.affordances, target.affordances)
            sign = -1 if limb.value.startswith("LEFT") else 1
            if limb.is_hand:
                old, new = canonical_geometry(source).hand_frame, canonical_geometry(target).hand_frame
                np.testing.assert_allclose(np.asarray(new.position) - old.position, [sign * .06, 0., .04], atol=1e-15)
                self.assertEqual(target.normal, (0., -1., 0.))
                self.assertEqual(target.radius, .02)
                self.assertLess(new.position[1], target.position[1])
            else:
                np.testing.assert_allclose(np.asarray(target.position) - source.position, [sign * .13, 0., .06], atol=1e-15)
                self.assertEqual(target.half_size, (.06, .075, .03))
                self.assertAlmostEqual(math.degrees(math.acos(canonical_geometry(target).foot_frame.normal[2])), 15.)
        meta = candidate["layout_metadata"]
        self.assertGreaterEqual(meta["initial_shoe_lateral_envelope_separation_m"], .025)
        self.assertAlmostEqual(meta["initial_target_shoe_lateral_separation_m"], .03)
        self.assertGreaterEqual(meta["initial_target_shoe_lateral_separation_m"], .025)
        self.assertEqual(set(meta["target_initial_shoe_lateral_clearances_m"]), set(layout.TARGET_HOLD_ORDER))
        self.assertAlmostEqual(meta["target_initial_shoe_lateral_clearances_m"]["left_reach_target"]["LEFT_FOOT"], .0825)
        self.assertAlmostEqual(meta["target_initial_shoe_lateral_clearances_m"]["reach_target"]["RIGHT_FOOT"], .0825)
        self.assertFalse(meta["physical_qualified"])
        self.assertEqual(meta["actual_regions"], candidate["scene"]["contact_regions"])

    def test_authored_target_shoe_bounds_fail_closed_without_pose_certification(self):
        rules = layout.contract()
        rules["targets"]["foot_outward_m"] = .12
        with patch.object(layout, "contract", return_value=rules), self.assertRaisesRegex(ValueError, "25 mm"):
            layout.layout_candidate(self.source["fixture_metadata"]["scene"])

    def test_declared_variants_are_distinct_frozen_actual_geometry_not_labels_or_pose(self):
        candidates = [layout.layout_candidate(self.source["fixture_metadata"]["scene"], r["id"])
            for r in layout.contract()["layouts"]]
        self.assertEqual(len({c["geometry_id"] for c in candidates}), 5)
        anchor, lateral, asymmetric, validation, test = [layout._scene(c["scene"]) for c in candidates]
        self.assertAlmostEqual(lateral.region("left_hand").position[2] - lateral.region("right_hand").position[2], .02)
        self.assertNotEqual(asymmetric.region("left_foot").position[2], asymmetric.region("right_foot").position[2])
        for scene in (validation, test):
            self.assertNotEqual(scene.region("left_hand").position[0], anchor.region("left_hand").position[0])
            self.assertNotEqual(scene.region("left_foot").position[2], anchor.region("left_foot").position[2])
        for candidate in candidates:
            self.assertEqual(candidate, layout.layout_candidate(self.source["fixture_metadata"]["scene"], candidate["id"]))
            self.assertEqual(candidate["geometry_id"], layout.geometry_id(candidate["scene"]))
        changed = deepcopy(candidates[0]["scene"])
        changed["walls"][0]["center"][2] += .001
        self.assertNotEqual(layout.geometry_id(changed), candidates[0]["geometry_id"])
        with self.assertRaises(ValueError):
            layout.layout_candidate(self.source["fixture_metadata"]["scene"], "renamed_test")

    def test_movement_sources_use_declared_hand_heights_foot_spans_and_actual_targets(self):
        base = self.source["fixture_metadata"]["scene"]
        original = {r["id"]: r for r in base["contact_regions"]}
        declared = {r["id"]: r for r in layout.contract()["layouts"]}
        expected = {"movement_anchor": (0., 1., 0.), "hand_lateral": (0., 1., 0.),
            "asymmetric": (.10, .90, .10), "validation_support": (.08, .92, .08),
            "test_support": (.12, .88, .12)}
        for identity, values in expected.items():
            definition = declared[identity]
            self.assertEqual(tuple(definition[k] for k in ("hand_height_shift_m", "foot_span_scale", "root_height_shift_m")), values)
            candidate = layout.layout_candidate(base, identity)
            rows = {r["id"]: r for r in candidate["scene"]["contact_regions"]}
            for limb in LIMBS:
                old, current = original[limb.lower()], rows[limb.lower()]
                sign = -1. if limb.startswith("LEFT") else 1.
                hand = limb.endswith("HAND")
                scale = definition["hand_span_scale" if hand else "foot_span_scale"]
                self.assertAlmostEqual(current["position"][0], scale * old["position"][0], places=15)
                height = definition["hand_height_shift_m"] if hand else 0.
                stagger = definition["hand_height_delta_m" if hand else "foot_height_delta_m"]
                self.assertAlmostEqual(current["position"][2], old["position"][2] + height - sign * stagger / 2, places=15)
                self.assertEqual(current["position"][1], old["position"][1])
                for key in old.keys() - {"position"}:
                    self.assertEqual(current[key], old[key])
                target = rows[layout.TARGETS[limb]]
                delta = [sign * definition["hand_target_outward_m"], 0., definition["hand_target_up_m"]] if hand else [sign * .13, 0., .06]
                np.testing.assert_allclose(np.asarray(target["position"]) - current["position"], delta, atol=2e-16, rtol=0)
                self.assertEqual(target["normal"], current["normal"])
                self.assertEqual(target["friction"], current["friction"])
            self.assertEqual(candidate["scene"]["walls"], base["walls"])
            self.assertEqual(candidate["scene"]["start_configuration"], base["start_configuration"])
            self.assertEqual(candidate["layout_metadata"]["actual_regions"][:4], candidate["scene"]["contact_regions"][:4])
            self.assertGreaterEqual(candidate["layout_metadata"]["initial_target_shoe_lateral_separation_m"], .025)
        asymmetric = layout._scene(layout.layout_candidate(base, "asymmetric")["scene"])
        self.assertAlmostEqual(asymmetric.region("left_foot").position[0], -.11475)
        self.assertAlmostEqual(asymmetric.region("right_foot").position[0], .11475)
        hand_height = sum(asymmetric.region(l.lower()).position[2] for l in LIMBS[:2]) / 2
        foot_height = sum(asymmetric.region(l.lower()).position[2] for l in LIMBS[2:]) / 2
        old_lever = original["left_hand"]["position"][2] - original["left_foot"]["position"][2]
        self.assertAlmostEqual(hand_height - foot_height - old_lever, .10)
        # Inside the hand span is legitimate candidate geometry, never a veto.
        for limb in LIMBS[2:]:
            self.assertTrue(asymmetric.region("left_hand").position[0]
                < asymmetric.region(limb.lower()).position[0] < asymmetric.region("right_hand").position[0])

    def test_a_b_keep_anchor_and_c_d_use_raised_asymmetric_support_source(self):
        base = self.source["fixture_metadata"]["scene"]
        anchor = layout.layout_candidate(base)
        asymmetric = layout.layout_candidate(base, "asymmetric")
        anchor_tasks = layout._tasks(anchor["scene"], anchor, "a" * 64, "b" * 64)
        movement_tasks = layout._tasks(asymmetric["scene"], asymmetric, "a" * 64, "b" * 64)
        self.assertEqual(anchor["layout_metadata"]["task_groups"], ["A_rest", "B_hand"])
        self.assertEqual(asymmetric["layout_metadata"]["task_groups"], ["A_rest", "C_foot", "D_asym"])
        self.assertFalse(any(t["id"].startswith("C_foot") for t in anchor_tasks))
        self.assertEqual(sum(t["id"].startswith("C_foot") for t in movement_tasks), 2)
        self.assertEqual(sum(t["id"].startswith("D_asym") for t in movement_tasks), 4)
        self.assertNotEqual(anchor["geometry_id"], asymmetric["geometry_id"])
        for t in movement_tasks:
            if t["operation"] == "rest":
                self.assertAlmostEqual(t["root_region"]["center_m3"][2], .9039330653885804)
                self.assertEqual(t["root_region"]["half_size_m3"], [.05, .06, .012])
            else:
                self.assertIsNone(t["root_region"])
            self.assertEqual(t["context"]["geometry_id"], asymmetric["geometry_id"])

    def test_generated_xml_contains_all_actual_targets_and_no_foot_equalities(self):
        candidate = layout.layout_candidate(self.source["fixture_metadata"]["scene"])
        tree = ET.fromstring(layout._model_xml(layout._scene(candidate["scene"]), ClimberProfile("baseline")))
        bodies = {b.get("name"): b for b in tree.findall("worldbody/body")}
        for hold in layout.HOLD_ORDER:
            self.assertIn("contact_" + hold, bodies)
            self.assertIsNotNone(bodies["contact_" + hold].find("geom"))
        for equality in tree.find("equality"):
            self.assertNotIn("foot", equality.get("name"))
        self.assertEqual(tree.find("option").get("timestep"), "0.002")

    def test_variants_change_world_geometry_not_rig_friction_solref_or_root_defaults(self):
        base = self.source["fixture_metadata"]["scene"]
        trees = []
        for definition in layout.contract()["layouts"]:
            candidate = layout.layout_candidate(base, definition["id"])
            tree = ET.fromstring(layout._model_xml(layout._scene(candidate["scene"]), ClimberProfile("baseline")))
            world = tree.find("worldbody")
            for node in list(world):
                if node.get("name", "").startswith("contact_"):
                    world.remove(node)
            for node in tree.find("equality"):
                self.assertNotIn("foot", node.get("name", ""))
                node.attrib.pop("anchor", None)
            trees.append(ET.tostring(tree))
        for tree in trees[1:]:
            self.assertEqual(tree, trees[0])

    def test_foundation_authenticates_bytes_full_xml_profile_and_exact_nominal_without_backend(self):
        rules = layout.contract()
        raw = json.dumps(self.source).encode()
        rules["foundation"]["source_bank_sha256"] = hashlib.sha256(raw).hexdigest()
        rules["foundation"]["model_xml_sha256"] = self.source["model_xml_sha256"]
        with patch.object(layout, "contract", return_value=rules), patch.object(Path, "read_bytes", return_value=raw):
            source, identity = layout._foundation()
        self.assertEqual(source, self.source)
        self.assertEqual(identity, rules["foundation"]["source_bank_sha256"])
        for change in (lambda s: s["fixture_metadata"]["profile"].update(rom_scale=1.1),
                       lambda s: s["fixture_metadata"]["seed_qpos"].__setitem__(2, .9),
                       lambda s: s["fixture_metadata"]["scene"]["contact_regions"][0].update(friction=.8),
                       lambda s: s["fixture_metadata"].update(mjcf_xml="<mujoco/>")):
            bad = deepcopy(self.source)
            change(bad)
            binary = json.dumps(bad).encode()
            rules["foundation"]["source_bank_sha256"] = hashlib.sha256(binary).hexdigest()
            with patch.object(layout, "contract", return_value=rules), patch.object(Path, "read_bytes", return_value=binary):
                with self.assertRaises(ValueError):
                    layout._foundation()
        with patch.object(Path, "read_bytes", return_value=b"{}"), self.assertRaisesRegex(ValueError, "pin"):
            layout._foundation()

    def test_author_preserves_cold_nominal_and_charges_every_ik_and_admission_prior(self):
        result = self.fake_author()
        bank = result.bank
        self.assertTrue(bank["authoring"]["complete"])
        np.testing.assert_array_equal(bank["starts"][0]["qpos"], result.seed)
        self.assertNotEqual(bank["model_xml_sha256"], self.source["model_xml_sha256"])
        self.assertEqual(len(result.solves), 2)
        self.assertEqual(len(result.admissions), 3)
        self.assertEqual(bank["authoring"]["optimizer_calls"], 17)
        self.assertEqual(result.events.count("charge"),
            result.events.count("solve") + result.events.count("admit") + result.events.count("prior"))
        self.assertEqual([(s["split"], s["root_z_offset_m"]) for s in bank["starts"]],
            [("train", 0), ("train", .02), ("heldout", .03)])
        for solved in result.solves:
            self.assertEqual(solved["support_frames"], result.frames)
        for start in bank["starts"]:
            self.assertFalse(start["physical_qualified"])
            self.assertFalse(start["physical_validated"])
            self.assertEqual(start["admission"]["steps"], 0)
        self.assertFalse(bank["physical_qualified"])

    def test_rest_requires_supported_region_acquisition_from_raised_starts_not_any_stable_posture(self):
        result = self.fake_author()
        bank = result.bank
        rest = next(t for t in bank["tasks"] if t["operation"] == "rest")
        self.assertEqual(rest["root_region"]["center_m3"], result.seed[:3].tolist())
        self.assertEqual(rest["root_region"]["half_size_m3"], [.05, .06, .012])
        measured = dict(active_contacts=rest["source_contacts"], force_ratio=1., stable_window_s=10.)
        self.assertFalse(task_satisfied(rest, **measured))
        nominal, raised, heldout = bank["starts"]
        self.assertTrue(task_satisfied(rest, root_position=np.asarray(nominal["qpos"][:3]), **measured))
        self.assertEqual(raised["root_z_offset_m"], .02)
        for start in (raised, heldout):
            self.assertFalse(task_satisfied(rest, root_position=np.asarray(start["qpos"][:3]), **measured))
        self.assertTrue(task_satisfied(rest, root_position=np.asarray(rest["root_region"]["center_m3"]), **measured))
        self.assertTrue(task_satisfied(rest | dict(root_region=None), root_position=raised["qpos"][:3], **measured))
        for t in bank["tasks"]:
            if t["operation"] != "rest":
                self.assertIsNone(t["root_region"])

    def test_variant_author_maps_cold_end_offsets_and_does_not_train_on_heldout_layouts(self):
        for identity in ("hand_lateral", "asymmetric", "validation_support", "test_support"):
            result = self.fake_author(dict(layout_id=identity))
            bank = result.bank
            self.assertEqual(bank["authoring"]["optimizer_calls"], 18)
            self.assertEqual(len(result.solves), 3)
            scene = layout._scene(bank["fixture_metadata"]["scene"])
            for limb, cold in result.frames.items():
                old_g = canonical_geometry(result.scene.region(result.scene.start_configuration[limb]))
                new_g = canonical_geometry(scene.region(scene.start_configuration[limb]))
                old, new = (old_g.hand_frame, new_g.hand_frame) if limb.is_hand else (old_g.foot_frame, new_g.foot_frame)
                mapped = result.solves[0]["support_frames"][limb]
                np.testing.assert_allclose(np.asarray(new.rotation).T @ (np.asarray(mapped.position) - new.position),
                    np.asarray(old.rotation).T @ (np.asarray(cold.position) - old.position), atol=5e-16)
                np.testing.assert_allclose(mapped.rotation, cold.rotation, atol=1e-15)
            if identity in ("validation_support", "test_support"):
                self.assertTrue(all(s["split"] == bank["layout"]["partition"] for s in bank["starts"]))
            for t in bank["tasks"]:
                bound = bind_task(t, bank["fixture_metadata"]["scene"])
                self.assertEqual(bound["context"]["model_sha256"], bank["model_xml_sha256"])
                self.assertEqual(bound["context"]["profile_sha256"], bank["fixture_metadata"]["profile_sha256"])
            self.assertEqual(bank["fixture_metadata"]["layout_metadata"]["task_groups"],
                next(r["task_groups"] for r in layout.contract()["layouts"] if r["id"] == identity))

    def test_raised_nominals_are_independent_whole_body_solves_preserving_toe_offsets_and_fixed_yaw(self):
        for identity in ("asymmetric", "validation_support", "test_support"):
            definition = next(r for r in layout.contract()["layouts"] if r["id"] == identity)
            result = self.fake_author(dict(layout_id=identity), foot_yaw=.17)
            bank, shift = result.bank, definition["root_height_shift_m"]
            self.assertEqual(bank["authoring"]["optimizer_calls"], 18)
            self.assertEqual(result.events.count("charge"), 3 + 3 + 12)
            self.assertEqual(len(result.solves), 3)
            self.assertEqual(len(result.admissions), 3)
            scene = layout._scene(bank["fixture_metadata"]["scene"])
            for solved, start, admitted in zip(result.solves, bank["starts"], result.admissions):
                expected_root = np.asarray(result.root.position) + [0., 0., shift + start["root_z_offset_m"]]
                np.testing.assert_array_equal(solved["root_target"].position, expected_root)
                self.assertEqual(solved["root_target"].rotation, result.root.rotation)
                np.testing.assert_array_equal(start["qpos"][:3], expected_root)
                np.testing.assert_array_equal(admitted, start["qpos"])
                self.assertNotEqual(start["qpos"][10], result.seed[10])
                self.assertEqual(solved["waist_target"], dict(waist_yaw=0., waist_pitch=0., waist_roll=0.))
                for limb, cold in result.frames.items():
                    old_g = canonical_geometry(result.scene.region(result.scene.start_configuration[limb]))
                    new_g = canonical_geometry(scene.region(scene.start_configuration[limb]))
                    old, new = (old_g.hand_frame, new_g.hand_frame) if limb.is_hand else (old_g.foot_frame, new_g.foot_frame)
                    mapped = solved["support_frames"][limb]
                    np.testing.assert_allclose(np.asarray(new.rotation).T @ (np.asarray(mapped.position) - new.position),
                        np.asarray(old.rotation).T @ (np.asarray(cold.position) - old.position), atol=5e-16, rtol=0)
                    np.testing.assert_allclose(mapped.rotation, cold.rotation, atol=1e-15, rtol=0)
                    if limb.is_foot:
                        self.assertGreater(np.linalg.norm(np.asarray(mapped.rotation) - new.rotation), .1)
                self.assertFalse(start["physical_qualified"])
            np.testing.assert_array_equal(bank["fixture_metadata"]["seed_qpos"], bank["starts"][0]["qpos"])
            np.testing.assert_array_equal(bank["fixture_metadata"]["seed_qpos"][:3], result.seed[:3] + [0., 0., shift])
            self.assertEqual(bank["fixture_metadata"]["source_four"], bank["fixture_metadata"]["scene"]["contact_regions"][:4])
            self.assertNotEqual(bank["fixture_metadata"]["source_four"], self.source["fixture_metadata"]["scene"]["contact_regions"])

    def test_failed_raised_nominal_is_not_replaced_by_translated_foundation_pose(self):
        result = self.fake_author(dict(layout_id="asymmetric"), reject_solve=(1,))
        self.assertFalse(result.bank["authoring"]["complete"])
        self.assertFalse(any(s["family"] == "nominal" for s in result.bank["starts"]))
        self.assertEqual(result.bank["rejected"][0]["id"], "asymmetric_nominal")
        self.assertEqual(result.bank["authoring"]["optimizer_calls"], 13)
        self.assertEqual(len(result.admissions), 2)
        np.testing.assert_array_equal(result.bank["fixture_metadata"]["seed_qpos"], result.seed)
        with patch.object(layout, "_foundation", return_value=(self.source, self.source_hash)), self.assertRaises(ValueError):
            layout.make_fixture(result.bank)

    def test_rejections_duplicates_and_headroom_are_metered_without_physics_claims(self):
        result = self.fake_author(dict(layout_id="hand_lateral"), reject_solve=(2,), reject_admit=(2,))
        self.assertTrue(result.bank["authoring"]["complete"])
        self.assertEqual(result.bank["authoring"]["optimizer_calls"], 25)
        self.assertEqual([r["root_z_offset_m"] for r in result.bank["rejected"]], [.02, .04])
        self.assertEqual(result.bank["rejected"][1]["details"], [dict(prior="rejected")])
        duplicate = self.fake_author(duplicate=True)
        self.assertFalse(duplicate.bank["authoring"]["complete"])
        self.assertEqual(len(duplicate.bank["starts"]), 1)
        for options, count in ((dict(quota=4), 4), (dict(used=61, quota=100), 3), (dict(headroom=90.), 0)):
            result = self.fake_author(**options)
            self.assertEqual(result.bank["authoring"]["optimizer_calls"], count)
            self.assertFalse(result.bank["authoring"]["complete"])
            self.assertTrue(result.bank["rejected"][-1]["incomplete"])

    def test_factory_exact_six_tuple_fresh_owners_no_capture_and_roundtrip_all_layouts(self):
        for definition in layout.contract()["layouts"]:
            bank = self.fake_author(dict(layout_id=definition["id"])).bank
            before = deepcopy(bank)
            first, backend = self.factory(bank)
            second, _ = self.factory(bank, ClimberProfile("baseline"))
            self.assertEqual(len(first), 6)
            model, data, scene, physical, seed, metadata = first
            self.assertIs(data.model, model)
            self.assertEqual(len(scene.contact_regions), 8)
            self.assertEqual(tuple(r.id for r in scene.contact_regions), layout.HOLD_ORDER)
            self.assertEqual(metadata["scene"]["contact_regions"], before["fixture_metadata"]["scene"]["contact_regions"])
            self.assertEqual(metadata["source_four"], before["fixture_metadata"]["scene"]["contact_regions"][:4])
            self.assertEqual(model.xml, bank["fixture_metadata"]["mjcf_xml"])
            self.assertEqual(scene.to_dict()["start_configuration"], bank["fixture_metadata"]["scene"]["start_configuration"])
            self.assertEqual(physical.to_dict(), bank["physical_parameters"])
            self.assertIsNot(model, second[0])
            self.assertIsNot(data, second[1])
            np.testing.assert_array_equal(seed, bank["fixture_metadata"]["seed_qpos"])
            backend.model.assert_called_once()
            backend.data.assert_called_once_with(model)
            seed[2] += 1
            metadata["source_four"][0]["position"][0] += 1
            self.assertEqual(bank, before)
            self.assertEqual(second[5], before["fixture_metadata"])
            arrays = task_arrays(bank["tasks"], bank["fixture_metadata"]["scene"], layout.HOLD_ORDER)
            self.assertEqual(arrays["target_positions"].shape[1], 3)
            for i, t in enumerate(bank["tasks"]):
                if t["operation"] == "rest":
                    expected = np.asarray(self.source["fixture_metadata"]["seed_qpos"][:3]) + [
                        0., 0., definition["root_height_shift_m"]]
                    self.assertEqual(t["root_region"]["center_m3"], expected.tolist())
                    self.assertEqual(t["root_region"]["half_size_m3"], [.05, .06, .012])
                    self.assertTrue(arrays["root_region_required"][i])
                else:
                    self.assertIsNone(t["root_region"])
                    self.assertFalse(arrays["root_region_required"][i])

    def test_factory_rejects_rehashed_xml_geometry_profiles_contacts_and_split_forgery_before_backend(self):
        bank = self.fake_author().bank
        changes = [lambda b: b.update(schema="stage1_pose_bank_v1"), lambda b: b.update(fixture="symmetric"),
            lambda b: b["layout"].update(partition="test"), lambda b: b["layout"].update(geometry_id="0" * 64),
            lambda b: b["physical_parameters"].update(strength_scale=2.),
            lambda b: b["fixture_metadata"]["profile"].update(rom_scale=1.1),
            lambda b: b["fixture_metadata"]["scene"]["contact_regions"][-1]["position"].__setitem__(2, .8),
            lambda b: b["fixture_metadata"]["layout_metadata"].update(source_four_preserved=False),
            lambda b: b["fixture_metadata"]["source_four"][0].update(friction=.8),
            lambda b: b["fixture_metadata"].update(source_bank_sha256="0" * 64),
            lambda b: b["fixture_metadata"].update(seed_qpos=[True] * 32),
            lambda b: b["starts"][0]["contacts"].update(LEFT_HAND="reach_target"),
            lambda b: b["starts"][0].update(physical_qualified=True),
            lambda b: b["starts"][0].update(preload=[float("nan")] * 25),
            lambda b: b["tasks"][0].update(stable_window_s=.1),
            lambda b: b["tasks"][0].pop("root_region"),
            lambda b: b["tasks"][0].update(root_region=None),
            lambda b: b["tasks"][0]["root_region"]["center_m3"].__setitem__(0, .01),
            lambda b: b["tasks"][0]["root_region"]["half_size_m3"].__setitem__(2, .03),
            lambda b: b["tasks"][1].update(root_region=deepcopy(b["tasks"][0]["root_region"])),
            lambda b: b["controller"].update(action_scale=1.)]
        def rehashed_xml(b):
            b["fixture_metadata"]["mjcf_xml"] += " "
            digest = hashlib.sha256(b["fixture_metadata"]["mjcf_xml"].encode()).hexdigest()
            b["model_xml_sha256"] = b["fixture_metadata"]["model_xml_sha256"] = digest
        changes.append(rehashed_xml)
        for change in changes:
            bad = deepcopy(bank)
            change(bad)
            with patch.object(layout, "_foundation", return_value=(self.source, self.source_hash)):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    layout.make_fixture(bad)
        heldout = self.fake_author(dict(layout_id="validation_support")).bank
        heldout["starts"][0]["split"] = "train"
        with patch.object(layout, "_foundation", return_value=(self.source, self.source_hash)), self.assertRaises(ValueError):
            layout.make_fixture(heldout)
        for profile in ("baseline", ClimberProfile("other"), ClimberProfile("baseline", strength_scale=2.)):
            with self.assertRaises(ValueError):
                self.factory(bank, profile)

    def test_invalid_authoring_request_is_rejected_before_budget_source_or_backend(self):
        budget = S(check=Mock(side_effect=AssertionError("No invalid budget access")))
        for c in (dict(fixture="symmetric"), dict(candidate=1), dict(candidate=True), dict(candidate=0.), dict(layout_seed=7)):
            with patch.object(layout, "_foundation", side_effect=AssertionError("No source access")), self.assertRaises(ValueError):
                layout.author_bank(c, budget)

    def test_factory_rejects_old_compact_source_metadata_and_unshifted_root_or_rest_goal(self):
        original = self.fake_author(dict(layout_id="asymmetric")).bank
        for change in (
            lambda b: b["fixture_metadata"].update(source_four=deepcopy(self.source["fixture_metadata"]["scene"]["contact_regions"])),
            lambda b: b["fixture_metadata"]["layout_metadata"].update(root_height_shift_m=0.),
            lambda b: b["tasks"][0]["root_region"].update(center_m3=self.source["fixture_metadata"]["seed_qpos"][:3]),
        ):
            bad = deepcopy(original)
            change(bad)
            with patch.object(layout, "_foundation", return_value=(self.source, self.source_hash)), self.assertRaises(ValueError):
                layout.make_fixture(bad)
        bad = deepcopy(original)
        bad["fixture_metadata"]["seed_qpos"][:3] = self.source["fixture_metadata"]["seed_qpos"][:3]
        bad["starts"][0]["qpos"] = list(bad["fixture_metadata"]["seed_qpos"])
        with patch.object(layout, "_foundation", return_value=(self.source, self.source_hash)), self.assertRaisesRegex(ValueError, "root-height shift"):
            layout.make_fixture(bad)


if __name__ == "__main__":
    unittest.main()
