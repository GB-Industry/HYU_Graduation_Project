import json
from pathlib import Path
import tempfile
import unittest

from boulder_v1.progressive_curriculum import ReachConfig


def parse(raw, layout="compact_anchor"):
    return ReachConfig.parse(raw, variant="body-v1", layout=layout, moving="LEFT_HAND")


class CurriculumTests(unittest.TestCase):
    def test_fixed_bank_is_stratified_and_deterministic(self):
        contract = parse(dict(stage=1, distance_m=[.0041, .010], direction="up"))
        self.assertEqual(parse(contract.as_dict()), contract)
        cases, ids = contract.cases(64)
        for case, expected in zip(cases, [.0041, .00705, .01], strict=True):
            self.assertAlmostEqual(case[1], expected)
        self.assertEqual([ids.count(i) for i in range(3)], [22, 21, 21])
        self.assertAlmostEqual(contract.cases(1)[0][0][1], .00705)

    def test_invalid_and_exposed_conditions(self):
        for config in (dict(stage=0), dict(stage=4), dict(stage=1, distance_m=[.01, .004]),
                       dict(stage=1, distance_m=[.0, float("nan")]), dict(replay_fraction=.25),
                       dict(orientation_deg=True), dict(mode="adaptive")):
            with self.subTest(config=config), self.assertRaises(ValueError):
                parse(config)
        with self.assertRaises(ValueError):
            parse({}, "asymmetric_high_step")

    def test_promotion_checks_both_layouts_and_stratifies_replay(self):
        row = dict(episodes=32, mean_stabilized=21, physically_valid=30, failure_counts={"timeout": 9, "support": 2})
        data = dict(schema="frozen-reach-promotion-v1", stage=1, variant="body-v1", moving="LEFT_HAND",
                    layouts={"compact_anchor": row})
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "evaluation.json"
            config = dict(stage=2, mode="progressive", promotion_report=str(path), replay_fraction=.25)
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "wide"):
                parse(config)
            data["layouts"]["wide"] = row
            path.write_text(json.dumps(data))
            cases, ids = parse(config).cases(64)
            self.assertEqual(cases[-1], (1, .0041, "normal", 0.))
            self.assertEqual(ids.count(len(cases) - 1), 16)
