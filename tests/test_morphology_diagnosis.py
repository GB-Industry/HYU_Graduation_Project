"""Fast parser/accounting tests. Mocked records are NOT native certificates."""
from copy import deepcopy
from dataclasses import replace
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from boulder_v1.morphology_envelope import study_profiles
from scripts import diagnose_morphology as diagnosis


def foot(speed=.0101, *, surface="geom_right_foot", admissible=True):
    return {"contacting": True, "supporting": speed <= .01, "slipping": speed > .01,
            "measurement_valid": True, "support_regions": ["right_foot"] if speed <= .01 else [],
            "support_surfaces": [surface] if speed <= .01 else [],
            "contacts": [{"region_id": "right_foot", "surface_geom": surface,
                          "normal_force": 400., "tangential_force": 30., "tangential_speed": speed,
                          "friction": .9, "friction_utilization": 30. / 360.,
                          "sole_alignment": .999, "surface_alignment": .999, "admissible": admissible}]}


def action():
    return {"limb": "LEFT_FOOT", "target": "foot_target", "dt_s": .002,
            "initial_contacts": {"LEFT_HAND": "left_hand", "RIGHT_HAND": "reach_target",
                                 "LEFT_FOOT": "left_foot", "RIGHT_FOOT": "right_foot"},
            "info": {"status": "CONTACT_LOSS", "native_time_s": 12.},
            "terminal_observation": {"phase": "LOAD"},
            "move": {"source": "left_foot", "steps": 100, "success": False, "released": True,
                     "guard_failure": {"force_epoch": "applied_preintegration_solve",
                         "feet": {"RIGHT_FOOT": foot()}, "hands": {}, "unintended_contacts": []}}}


class MorphologyDiagnosisTests(unittest.TestCase):
    def test_bounded_bank_has_unchanged_limbs_and_only_one_rom_variant(self):
        profiles, stock = diagnosis.diagnostic_profiles(), study_profiles()
        self.assertEqual(set(profiles), {"longer", "shorter", "typical_rom95"})
        for name in ("longer", "shorter"):
            self.assertEqual(profiles[name], replace(stock[name], grip_recovery_rate=.1))
        self.assertEqual(profiles["typical_rom95"], replace(stock["baseline"],
                         name="typical_rom95", rom_scale=.95, grip_recovery_rate=.1))

    def test_loaded_stance_slip_is_native_not_geometric_or_global(self):
        record = action()
        before = deepcopy(record)
        result = diagnosis.diagnose_action(record)
        self.assertEqual(result["classification"], "NATIVE_STANCE_FOOT_SLIP")
        measured = result["feet"]["RIGHT_FOOT"]
        self.assertEqual(measured["own_admissible_normal_force_N"], 400.)
        self.assertEqual(measured["max_loaded_speed_m_s"], .0101)
        self.assertFalse(measured["supported_hold_geometry"])
        self.assertEqual(result["force_solve_time_s"], 11.998)
        self.assertIn(["left_foot_geom", "geom_foot_target"], result["allowed_body_contact_pairs"])
        self.assertNotIn(["left_foot_geom", "geom_left_foot"], result["allowed_body_contact_pairs"])
        self.assertEqual(record, before)

    def test_own_support_does_not_accept_floor_or_wrong_identity(self):
        measured = diagnosis.foot_measurements(foot(.001, surface="floor"), "right_foot")
        self.assertEqual(measured["own_contact_count"], 0)
        self.assertEqual(measured["own_normal_force_N"], 0)
        self.assertFalse(measured["supported_hold_geometry"])
        measured = diagnosis.foot_measurements(foot(.01), "right_foot")
        self.assertTrue(measured["supported_hold_geometry"])

    def test_friction_alignment_and_unintended_contact_are_not_hidden_by_slip(self):
        record = action()
        record["move"]["guard_failure"]["feet"]["RIGHT_FOOT"] = foot(admissible=False)
        record["move"]["guard_failure"]["unintended_contacts"] = [{"force_N": 7.}]
        result = diagnosis.diagnose_action(record)
        self.assertEqual(result["classification"], "UNINTENDED_LOADED_BODY_CONTACT")
        self.assertIn("RIGHT_FOOT_FRICTION_OR_ALIGNMENT_FAILURE", result["symptoms"])
        self.assertEqual(result["guard_failure"], record["move"]["guard_failure"])

    def test_candidate_exhaustion_has_no_native_action_or_global_claim(self):
        record = {"info": {"status": "BOUNDED_CANDIDATE_SET_EXHAUSTED"}, "move": None,
                  "candidate_selection": {"assessments": [[name, {"classification": "ROM_LIMITED",
                      "reason": "active shoulder yaw limit", "geometric_feasible": False,
                      "support_feasible": None, "diagnostics": {"active_rom_limits": ["right_shoulder_yaw"]}}]
                      for name in ("default", "neutral_yaw", "conservative")]}}
        result = diagnosis.diagnose_action(record)
        self.assertEqual(result["stage"], "IK_CANDIDATE")
        self.assertEqual(result["native_action_steps"], 0)
        self.assertEqual(len(result["candidates"]), 3)
        self.assertTrue(all(c["active_rom_limits"] == ["right_shoulder_yaw"] for c in result["candidates"]))
        self.assertIn("not global physical infeasibility", result["scope"])

    def test_archived_missing_terminal_uses_phase_evidence(self):
        record = action()
        del record["terminal_observation"]
        record["move"]["phases"] = ["SOURCE_STABILIZE", "LOAD"]
        record["move"]["guard_failure"]["force_epoch"] = "fresh_endpoint_solve"
        result = diagnosis.diagnose_action(record)
        self.assertEqual(result["phase"], "LOAD")
        self.assertEqual(result["force_solve_time_s"], 12.)

    def test_plan_never_constructs_fixture_or_executes_native(self):
        with patch.object(diagnosis, "BoulderEnv") as env, \
                patch.object(diagnosis, "run_ascending_sequence") as ascent, \
                patch.object(diagnosis, "archive_comparison") as archived, \
                patch("builtins.print"):
            self.assertEqual(diagnosis.main(["--plan"]), 0)
        env.assert_not_called()
        ascent.assert_not_called()
        archived.assert_not_called()

    def test_native_runner_serializes_typed_metadata_even_on_source_failure(self):
        profile = study_profiles()["longer"]
        data = SimpleNamespace(time=0., warning=[], qfrc_applied=np.zeros(2),
                               xfrc_applied=np.zeros(2), qfrc_actuator=np.zeros(6))
        env = SimpleNamespace(model=object(), data=data, manager=None,
                              fixture_inputs={"typed_profile": profile}, close=lambda: None)
        with patch.object(diagnosis, "BoulderEnv", return_value=env), \
                patch.object(diagnosis, "model_facts", return_value={"compiled_model_sha256": "hash"}), \
                patch.object(diagnosis, "_model_hash", return_value="hash"), \
                patch.object(diagnosis, "make_ascending_fixture", side_effect=ValueError("source IK failed")):
            record = diagnosis.run_rl_diagnosis(profile)
        self.assertEqual(record["status"], "SOURCE_INITIALIZATION_FAILURE")
        self.assertFalse(record["source_valid"])
        self.assertEqual(record["fixture_inputs"]["typed_profile"], profile.to_dict())
        json.dumps(record, allow_nan=False)

    def test_model_parity_excludes_scene_bodies_and_geometries(self):
        class Named:
            def __init__(self, name, identity):
                self.name, self.id = name, identity

        bodies = [Named("world", 0), Named("hold", 1), Named("climber_root", 2), Named("pelvis", 3)]
        geoms = [Named("geom_hold", 0), Named("pelvis_geom", 1)]
        model = SimpleNamespace(body=lambda i: bodies[2] if i == "climber_root" else bodies[i],
            geom=lambda i: geoms[i], body_rootid=np.array([0, 1, 2, 2]), nbody=4, ngeom=2,
            nq=0, nv=0, nu=0, neq=0, njnt=0, body_mass=np.array([0., 10., 2., 8.]),
            body_inertia=np.zeros((4, 3)), body_pos=np.zeros((4, 3)),
            body_subtreemass=np.array([20., 10., 10., 8.]), geom_bodyid=np.array([1, 3]),
            geom_size=np.ones((2, 3)), geom_pos=np.zeros((2, 3)), geom_type=np.array([1, 1]),
            actuator_trnid=np.empty((0, 2), dtype=int), actuator_gear=np.empty((0, 6)),
            actuator_ctrlrange=np.empty((0, 2)))
        with patch.object(diagnosis, "_model_hash", return_value="hash"):
            facts = diagnosis.model_facts(model)
        self.assertEqual(facts["body_mass_kg"], {"climber_root": 2., "pelvis": 8.})
        self.assertEqual(set(facts["humanoid_geoms"]), {"pelvis_geom"})


if __name__ == "__main__":
    unittest.main()
