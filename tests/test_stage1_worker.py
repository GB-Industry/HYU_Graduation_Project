"""Pure comparison contracts; no actor, environment, optimizer or rendering."""
import unittest
from types import SimpleNamespace
from scripts.stage1_worker import comparison, physical_valid, contracts, training_admission


class Stage1WorkerTests(unittest.TestCase):
    def row(self, upper=1., **changes):
        return dict(completed_horizon=True, operational_abort=False, failure=0,
            duration_s=6., valid_contact_s=6., stable_s=5.9,
            upper_motor_normalized_torque_squared_time_mean=upper,
            all_motor_normalized_torque_squared_time_mean=2.) | changes

    def test_preregistered_mean_effort_not_work_or_reward(self):
        self.assertTrue(comparison(self.row(), self.row(.89))["passes_effort_threshold"])
        self.assertFalse(comparison(self.row(), self.row(.91))["passes_effort_threshold"])

    def test_failed_short_unstable_or_invalid_contact_cannot_win(self):
        for changes in (dict(completed_horizon=False), dict(failure=3), dict(operational_abort=True),
                dict(duration_s=2.), dict(valid_contact_s=5.8), dict(stable_s=5.)):
            row = self.row(.01, **changes)
            self.assertFalse(physical_valid(row))
            self.assertIsNone(comparison(self.row(), row)["upper_effort_ratio"])

    def test_zero_effort_denominator_is_not_fabricated_improvement(self):
        self.assertFalse(comparison(self.row(0.), self.row(0.))["passes_effort_threshold"])

    def test_checkpoint_contract_uses_canonical_learner_schema(self):
        env = SimpleNamespace(observation_size=552,
            contracts=dict(abi="stance", model_xml_sha256="a"*64, observation_version="stance_obs",
                observation_size=552, pose_bank_sha256="b"*64, horizon_s=6., controller="PD", reward_spec={}),
            identity=dict(model_xml_sha256="a"*64, nq=32, nv=31, nu=25, gpu_option_overrides={}))
        value = contracts(env)
        self.assertEqual(set(value), {"model_abi", "observation", "action", "profile", "environment"})
        self.assertEqual(value["observation"], dict(id="stance_obs", size=552))
        self.assertEqual(value["action"]["size"], 26)
        self.assertNotIn("split", value["environment"])

    def test_training_requires_sealed_gate_heldout_and_nonoptimized_starts(self):
        a = dict(split="train", contacts={"LEFT_FOOT":"a"}, physical_validated=True, role="unoptimized_ppo_start")
        b = a | dict(contacts={"LEFT_FOOT":"b"})
        h = a | dict(split="heldout")
        training_admission(dict(starts=[a,b,h]), dict(training_gate=True))
        for bank, gate in ((dict(starts=[a,b]), True), (dict(starts=[a,b,h]), False),
                (dict(starts=[a,b,h | dict(role="efficient_candidate")]), True)):
            with self.assertRaises(ValueError):
                training_admission(bank, dict(training_gate=gate))


if __name__ == "__main__":
    unittest.main()
