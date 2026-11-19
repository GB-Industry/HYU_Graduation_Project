"""Engine/NN-free Reach20 contracts, numeric data checks and literal encoder parity."""
import ast
from collections import namedtuple
from copy import deepcopy
from pathlib import Path
import tempfile
from types import SimpleNamespace as S
import unittest

import numpy as np

from scripts import contact_task_worker as w, contact_task_target_policy as p
from scripts import research_reach as reach, research_v2_campaign as v2
from tests import test_contact_task_worker as owners
from tests import test_contact_task_policy as old
from newtests.test_contact_task_target_policy import observation_fixture, encode, config, fakes, contract


class Reach20Tests(unittest.TestCase):
    def normalizer(self):
        s = object.__new__(v2.Supervisor)
        s.rules = dict(v2.POLICY)
        s._normalizer = object.__new__(v2.base.contract.Supervisor)
        s._normalizer.rules = s.rules
        return s

    def request(self, **changes):
        return config(controller="task_space_reach", horizon_s=20.,
            task_list=[fakes.task_fixture("transfer")]) | changes

    def test_explicit_reach20_only_old_target_guards_and_frozen_quota(self):
        s = self.normalizer()
        c = s.validate_config(self.request())
        self.assertEqual(c["horizon_s"], 20.)
        self.assertEqual(s.validate_config(c), c)
        self.assertEqual(s.quota(c), reach.r.ZERO)
        for change in (dict(horizon_s=12.), dict(horizon_s=10.), dict(phase="anchor")):
            with self.assertRaises(ValueError):
                s.validate_config(self.request(**change))
        for change in (dict(horizon_s=20.), dict(task_list=[fakes.task_fixture("transfer")])):
            with self.assertRaises(ValueError):
                s.validate_config(config(**change))
        for mode, operation in (("gpu_validate", "validate"), ("gpu_eval", "evaluate")):
            c = s.validate_config(self.request(mode=mode, operation=operation, native_control="positive",
                decisions=1000, nworld=6, checkpoint_job="a"*32 if mode == "gpu_eval" else None,
                checkpoint=reach.INITIAL if mode == "gpu_eval" else None))
            self.assertEqual(s.quota(c)["policy_decisions"], (32 if mode == "gpu_validate" else 8)*1000*6)
        c = s.validate_config(self.request(operation="initialize_reach", native_control="positive",
            checkpoint_job=reach.SOURCE, checkpoint=reach.CHECKPOINT, bank_job=None, task_list=None))
        reach._config(c, s)
        self.assertEqual(s.quota(c), reach.r.ZERO)
        for field, value in (("updates", 1), ("decisions", 1), ("checkpoint", "checkpoint-0000000000")):
            with self.assertRaises(ValueError):
                s.validate_config(c | {field: value})

    def test_spec_binding_and_evaluation_use_1000_steps_not_legacy_600(self):
        h = owners.WorkerTests()
        h.setUp()
        self.addCleanup(h.doCleanups)
        c = h.c | dict(controller="task_space_reach", phase="contact_physical", horizon_s=20., decisions=1000)
        tasks, spec = w._spec(c, h.bank)
        self.assertEqual(spec["task_horizon_s"], 20.)
        self.assertEqual(spec["task_budget_contract"], "contact_task_reach20_v1")
        self.assertNotEqual(w._physical_signature(h.bank), w._physical_signature(h.bank, horizon_s=20.))
        self.assertNotIn("task_horizon_s", w._spec(h.c, h.bank)[1])
        with self.assertRaises(ValueError):
            w._preflight(c | dict(decisions=600), h.bank, h.budget)
        env = owners.FakeEnv(6, h.bank, tasks, controller="task_space_reach")
        env.horizon_s, env.terminal_ticks = 20., 10000
        env.contracts["controller"] = w._pure().stance.controller_contract(env.contracts["controller"], env.controller)
        binding = w.binding(env)
        self.assertEqual(binding["environment"]["horizon_s"], 20.)
        self.assertEqual(binding["environment"]["controller"]["task_budget_s"], 20.)
        b = owners.backend()
        initial = w._initial(b, env, 0)
        rows, trace, status = w.evaluate(b, env, initial, lambda state: np.zeros((6, 26)), h.budget)
        self.assertEqual(status["actual_inner_steps"], 1000)
        self.assertTrue(status["horizon_executed"])
        self.assertEqual(len(trace["time_s"]), 1001)
        self.assertTrue(all(r["actual_duration_s"] == 20. for r in rows))

    def test_initializer_contract_and_all_numeric_parameters_stats_and_fresh_state(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            source, target = Path(tmp)/"source", Path(tmp)/"target"
            original = old.numeric_checkpoint(source)
            original.update(contracts=contract(), config=w._ppo_profile(10),
                curriculum=dict(stage=w.FAMILY, teacher_free=True, jobs=[reach.SOURCE],
                    qualification_history=[dict(old=True)], trained_geometry_ids=["seen"]))
            (source/"manifest.json").write_text(w.json.dumps(original))
            copied = old.numeric_checkpoint(target, mutate=lambda a: a.update(leaf_0028=np.array([1, 2], np.uint32)))
            copied.update(contracts=reach._contract(original), config=w._ppo_profile(10),
                curriculum=dict(stage=w.FAMILY, teacher_free=True, jobs=[], qualification_history=[], trained_geometry_ids=["seen"]))
            (target/"manifest.json").write_text(w.json.dumps(copied))
            pins = {n: w._sha(target/n) for n in ("manifest.json", "state.npz")}
            self.assertEqual(reach._numeric(target, pins, source, original, [1, 2]), copied)
            p._contract(copied)
            self.assertEqual(original["contracts"]["environment"]["horizon_s"], 12.)
            wrong = deepcopy(copied)
            wrong["contracts"]["environment"]["horizon_s"] = 12.
            with self.assertRaises(ValueError):
                p._contract(wrong)
            with self.assertRaisesRegex(ValueError, "RNG"):
                reach._numeric(target, pins, source, original, [9, 9])

    def test_actual_transfer_state_tracks_landed_assignment_and_terminal_completion(self):
        f = observation_fixture("transfer", "LEFT_HAND", landed=True)
        state = p.observation_state(f.task, f.bank, dict(root_position=f.data.qpos[:3], target_reference_feasible=True),
            controller="task_space_reach", horizon_s=20.)
        sample = fakes.sample_fixture(f.task)
        sample = fakes.cleared(sample, 0)
        sample["hand_active_counts"][0], sample["hand_rows"][0] = 1, 3
        sample["current_intent"] = f.sample["current_intent"]
        evidence = dict(ready=True, released=True, released_now=False, task_qualified=True, landed=True, valid=True,
            source_ticks=0, task_ticks=251, landing_ticks=264, landing_window_s=.526, task_window_s=.5,
            source_window_s=0., applied_target_reference_feasible=True, endpoint_target_reference_feasible=True,
            target_reference_feasible=True, applied_root_region_inside=True, endpoint_root_region_inside=True)
        actual = p.advance_observation_state(state, f.task, sample, sample, evidence, fakes.layout.HOLD_ORDER)
        self.assertEqual(actual["assigned"][0], actual["goals"][0])
        self.assertTrue(actual["skill_complete"])
        self.assertTrue(actual["separated"][0])
        np.testing.assert_array_equal(actual["support_ticks"], 0)

    def test_all636_match_actual_observe_bodies_at_20s_transfer_states_numpy_only(self):
        one_hot = lambda x, n, dtype=np.float32: (np.asarray(x)[..., None] == np.arange(n)).astype(dtype)
        namespace = dict(jax=S(nn=S(one_hot=one_hot)), jp=np, task_features=fakes.task_api.task_features)
        for name, cls, methods in (("gpu_env", "GpuClimbingEnv", {"_observe"}),
                ("gpu_contact_task_env", "GpuContactTaskEnv", {"_observe", "_support_parts"})):
            tree = ast.parse((w.ROOT/"src/boulder_v1"/(name+".py")).read_text())
            body = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
            body = [deepcopy(n) for n in body.body if isinstance(n, ast.FunctionDef) and n.name in methods]
            module = ast.fix_missing_locations(ast.Module(body=[ast.ClassDef(name=cls, bases=[], keywords=[], body=body, decorator_list=[])], type_ignores=[]))
            exec(compile(module, "fenced_numpy_observation_body", "exec"), namespace)
        for limb in p.LIMBS[:2]:
            for detached, landed, complete, ticks in ((False, False, False, 0), (True, False, False, 4109),
                    (False, True, False, 6846), (False, True, True, 7110)):
                f = observation_fixture("transfer", limb, detached=detached, landed=landed)
                f.state.update(controller="task_space_reach", horizon_s=20., ticks=ticks, skill_complete=complete)
                e, s, m = namespace["GpuContactTaskEnv"](), f.state, f.state["evidence"]
                e.nworld, e.holds, e.task, e.dt, e.grip_capacity = 1, fakes.layout.HOLD_ORDER, "contact_task", .002, 850.
                e.effectors, e.effector_geoms, e.root_body = np.arange(4), np.arange(4), 1
                e.gear, e.ranges = f.model.actuator_gear[:, 0], f.model.jnt_range
                e.hold_sites = np.array([np.arange(4, 12)]*2+[np.arange(12, 20)]*2)
                e.profile = np.array([v for k, v in f.profile.to_dict().items() if k not in ("name", "power_scale")])
                e.quality, e.hold_friction = np.array([r.grip_quality for r in f.scene.contact_regions]), np.array([r.friction for r in f.scene.contact_regions])
                e.upper_mask = np.array([any(k in n for k in ("shoulder", "elbow", "wrist")) for n in fakes.posture.MOTOR_NAMES])
                e._bank_qpos = np.array([f.pose["qpos"]])
                e.task_data = fakes.task_api.task_arrays([f.task], f.bank["fixture_metadata"]["scene"], e.holds)
                e._gap = lambda data, contacts: f.sample["hold_gaps_m"][np.arange(4)[None], np.maximum(contacts, 0)]
                endpoint = S(qpos=f.data.qpos[None], qvel=f.data.qvel[None], qfrc_actuator=f.data.qfrc_actuator[None],
                    site_xpos=f.all_sites[None], geom_xpos=f.data.geom_xpos[None], geom_xmat=f.data.geom_xmat.reshape(1, 12, 3, 3), subtree_com=f.data.subtree_com[None])
                hand_ids = [e.holds.index(f.manager.attachments[fakes.Limb(l)].region.id) if fakes.Limb(l) in f.manager.attachments else -1 for l in p.LIMBS[:2]]
                force, slip, utilization = np.zeros((2, 8)), np.zeros((2, 8)), np.zeros((2, 8))
                for foot, fn in enumerate((100., 150.)):
                    h = e.holds.index(f.task["source_contacts"][p.LIMBS[foot+2]])
                    force[foot, h], slip[foot, h], utilization[foot, h] = fn, .002+foot*.001, .5/(.8*fn)
                patch_data = np.array([[.8, .75, -1., 1., 0., 1., 0., 1.], [-.8, .75, -1., 1., 0., 1., 0., 1.]])
                measurement = S(hand_hold=np.array([hand_ids]), hand_load=np.array([[f.sample["hands"][fakes.Limb(l)]["load_N"] for l in p.LIMBS[:2]]]),
                    hand_active=f.sample["hand_active_counts"][None], hand_rows=f.sample["hand_rows"][None],
                    foot_force=force[None], foot_slip=slip[None], foot_utilization=utilization[None],
                    contacts=f.sample["hold_contact_counts"][None], foot_patch=patch_data[None], external_world=np.zeros((1, 4, 3)))
                metrics = {k: np.array([m[k]]) for k in ("force_ratios", "task_window_s", "force_baseline_available", "source_window_s", "separation_window_s", "target_reference_feasible")}
                metrics.update(phase=np.array([m["phase_index"]]), feedforward_Nm=s["feedforward"][None], low_valid=np.array([s["plan_valid"][0]]),
                    high_valid=np.array([s["plan_valid"][1]]), root_goal_delta_m=np.array([np.array(f.task["root_region"]["center_m3"])-f.data.qpos[:3]]),
                    root_half_size_m=e.task_data["root_region_sizes"], root_region_required=np.array([True]))
                values = {k: np.array([s[k]]) for k in ("reference", "rate", "previous_action", "assigned", "goals", "admitted", "separated", "support_ticks", "ready_ticks", "ticks", "forbidden", "release_ticks", "skill_complete", "commands")}
                values.update(obs=np.zeros((1, 636)), moving=e.task_data["moving_codes"], stamina=np.array([[.93, .87]]), metrics=metrics, start_index=np.array([0]))
                state = namedtuple("ObservationOnlyState", values)(**values)
                expected = e._observe(state, endpoint, measurement).obs[0]
                np.testing.assert_allclose(encode(f), expected, atol=2e-6, rtol=2e-6)


if __name__ == "__main__":
    unittest.main()
