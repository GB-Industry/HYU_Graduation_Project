import unittest
from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import patch

import jax.numpy as jp
import numpy as np

from boulder_v1.unified_body import Variant
from boulder_v1.unified_contact import build_contact_model
from boulder_v1.unified_layouts import make_unified_layout
from boulder_v1.unified_native import NativeContactEnv
from boulder_v1 import whole_body_env as stance


class ResetBankTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cm = build_contact_model(make_unified_layout("compact_anchor"), Variant.BODY)

    def env(self, count=4, **kwargs):
        owner = SimpleNamespace(dt=self.cm.native.opt.timestep, contract={"contract_sha256": "test"})
        with patch.object(stance, "WarpContactEnv", return_value=owner):
            return stance.WholeBodyEnv(self.cm, count, **kwargs)

    def test_nominal_keeps_legacy_contract(self):
        default = self.env()
        nominal = self.env(reset_bank=" NOMINAL ")
        self.assertEqual(nominal.reset_bank, "nominal")
        self.assertEqual(nominal.contracts, default.contracts)
        self.assertNotIn("reset_bank", default.contracts["environment"])
        np.testing.assert_array_equal(nominal.episode_base, np.broadcast_to(default.base, (4, 27)))
        with self.assertRaisesRegex(ValueError, "reset_bank"):
            self.env(reset_bank=False)

    def test_disjoint_reproducible_and_mirrored_cases(self):
        train = self.env(6, reset_bank=" Perturbed ")
        repeat = self.env(6, reset_bank="perturbed", controller="locked")
        left = self.env(6, reset_bank="perturbed", side="left")
        held = self.env(6, reset_bank="heldout")
        banks = [env.contracts["environment"]["reset_bank"] for env in (train, repeat, left, held)]
        self.assertEqual(banks[0], banks[1])
        self.assertEqual(banks[0]["lane_cases"], [0, 1, 2, 3, 0, 1])
        self.assertNotEqual(banks[0]["bank_sha256"], banks[3]["bank_sha256"])
        self.assertTrue(set(map(tuple, banks[0]["offsets_deg"])).isdisjoint(map(tuple, banks[3]["offsets_deg"])))
        roll = train.names.index("waist_roll")
        offsets = np.array(banks[0]["offsets_deg"])
        offsets[:, roll] *= -1
        np.testing.assert_array_equal(offsets, banks[2]["offsets_deg"])
        np.testing.assert_array_equal(train.episode_base[:2], train.episode_base[4:])

    def test_report_records_measured_lane_deltas_and_loads(self):
        env = self.env(2, reset_bank="heldout")
        qpos = jp.zeros((2, self.cm.native.nq))
        com = jp.zeros((2, self.cm.native.nbody, 3))
        nominal = SimpleNamespace(data=SimpleNamespace(qpos=qpos, subtree_com=com))
        shifted = SimpleNamespace(data=SimpleNamespace(qpos=qpos.at[:, 0].set(jp.array([.006, -.012])), subtree_com=com))
        epoch = SimpleNamespace(load_world=jp.ones((2, 2, 3)))
        foot = jp.array([[200., 250.], [240., 210.]])
        with patch.object(env, "_samples", side_effect=[(None, foot, None, None, foot/5, None),
                                                        (None, foot+10, None, None, None, None)]):
            report = env._measure_reset_bank(nominal, epoch, shifted, epoch)
        np.testing.assert_allclose(np.array(report["root_delta_m"])[:, 0], [.006, -.012])
        np.testing.assert_array_equal(report["foot_normal_N"], foot)
        np.testing.assert_array_equal(report["nominal_foot_normal_N"], foot+10)
        self.assertEqual(report["bank_sha256"], env.contracts["environment"]["reset_bank"]["bank_sha256"])
        with self.assertRaisesRegex(ValueError, "outside measured perturbation bounds"):
            env._measure_reset_bank(nominal, epoch, nominal, epoch)

    def test_native_motor_only_replay_has_guarded_nontrivial_starts(self):
        # Native checks physical plausibility; production still requires fresh Warp admission.
        for name in ("perturbed", "heldout"):
            env = self.env(reset_bank=name)
            allowed = {frozenset((g, self.cm.hold_geoms[h])) for g, h in zip(self.cm.limb_geoms, env.targets)}
            base, ff, kp, kd, gear, lo, hi, limits = map(np.asarray, (
                env.base, env.ff, env.kp, env.kd, env.gear, env.lo, env.hi, env.ranges))
            source = env.contracts["environment"]["reset_bank"]["source_settle_ticks"]
            ramp, settle, calm = env._bank_ticks
            for lane, ref in enumerate(np.asarray(env.episode_base)):
                with self.subTest(bank=name, lane=lane):
                    native = NativeContactEnv(self.cm, env.qpos)
                    d = native.data
                    ft = (np.arange(2), env.targets[2:])
                    for i in range(source + ramp + settle):
                        u = np.clip((i + 1 - source) / ramp, 0., 1.)
                        target = base + u*u*(3. - 2.*u)*(ref - base)
                        ctrl = np.clip((ff + kp*(target-d.qpos[env.qadr])-kd*d.qvel[env.vadr])/gear, lo, hi)
                        step = native.step(ctrl, np.full(2, i == 0, dtype=int), env.targets[:2])
                        for epoch in (step.applied, step.endpoint, step.current):
                            self.assertTrue(np.all(epoch.hand_hold == env.targets[:2]) and epoch.grip_valid.all())
                            self.assertTrue(epoch.foot_support[ft].all())
                            self.assertFalse(epoch.loaded_pairs - allowed)
                        q = d.qpos[env.qadr]
                        self.assertTrue(np.all((q >= limits[:, 0]-1e-6) & (q <= limits[:, 1]+1e-6)))
                        if i == source - 1:
                            nominal = d.qpos.copy()
                        if i >= source + ramp + settle - calm - 1:
                            self.assertLessEqual(np.linalg.norm(d.qvel[:3]), .02)
                            self.assertLessEqual(np.linalg.norm(d.qvel[3:6]), .05)
                            self.assertLessEqual(np.abs(d.qvel[env.vadr]).max(), .10)
                    delta = d.qpos - nominal
                    self.assertGreaterEqual(env._bank_directions[lane] * delta[0], stance._MIN_BANK_LATERAL_M)
                    self.assertLessEqual(np.linalg.norm(delta[:3]), stance._MAX_BANK_ROOT_M)
                    self.assertLessEqual(np.rad2deg(np.abs(delta[env.qadr]).max()), stance._MAX_BANK_JOINT_DEG)
                    self.assertFalse(np.any(d.qfrc_applied) or np.any(d.xfrc_applied))

    def test_precondition_rejects_a_single_early_failure_at_any_epoch(self):
        class Data(NamedTuple):
            qpos: object
            qvel: object
            tick: object

        class State(NamedTuple):
            data: Data
            bad: object

        class Epoch(NamedTuple):
            foot_support: object
            hand_hold: object
            grip_valid: object
            loaded_other: object
            collision_world: object

        env = self.env(2, reset_bank="perturbed")
        env._bank_ticks = (3, 3, 2)
        h = len(self.cm.hold_ids)
        targets = jp.broadcast_to(jp.asarray(env.targets[:2]), (2, 2))
        clean = Epoch(jp.ones((2, 2, h), bool), targets, jp.ones((2, 2), bool),
                      jp.zeros(2, bool), jp.zeros((2, 4, h, 3)))
        state = State(Data(jp.broadcast_to(jp.asarray(env.qpos), (2, self.cm.native.nq)),
                           jp.zeros((2, self.cm.native.nv)), jp.int32(0)), jp.zeros(2, bool))

        def advance(state, control, intent, target, mode):
            d = state.data
            failed = clean._replace(foot_support=clean.foot_support.at[1, 0, env.targets[2]].set(d.tick != 1))
            epochs = {k: failed if k == bad_epoch else clean for k in ("applied", "endpoint", "current")}
            return state._replace(data=d._replace(tick=d.tick+1)), SimpleNamespace(**epochs)

        env.owner._step_impl = advance
        bad_epoch = None
        ready, _ = env._precondition(state, clean, targets)
        self.assertEqual(int(ready.data.tick), 6)
        for bad_epoch in ("applied", "endpoint", "current"):
            with self.subTest(epoch=bad_epoch), self.assertRaisesRegex(ValueError, r"bank tick 2: reasons=\[0 1\]"):
                env._precondition(state, clean, targets)
