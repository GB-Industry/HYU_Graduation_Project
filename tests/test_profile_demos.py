"""Pure synthetic provenance/transport tests; no native environment is compiled."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts import build_profile_demos as demos


def fixture():
    cases, records = [], []
    for name, capacity in (("strong", 850.), ("weak_slow", 425.), ("weak_fast", 425.)):
        for task in ("symmetric", "left_grip_easy", "right_grip_easy"):
            case = {"name": f"{name}/{task}", "profile_key": name, "task_key": task,
                    "profile": {"grip_capacity": capacity}, "task": {"name": task}}
            cases.append(case)
            for route, moves in demos.ROUTES.items():
                wrong = capacity == 425. and (task, route) in (("left_grip_easy", "A"), ("right_grip_easy", "B"))
                decisions = [{"requested_action": {"limb": limb, "target": target, "index": step},
                              "requested_reference_admissible": True, "structural_mask_count": 11,
                              "checks": {"native": True}, "info": {"goal_reached": step == 2},
                              "terminated": step == 2, "truncated": False}
                             for step, (limb, target) in enumerate(moves)]
                records.append({"scope_case": case["name"], "profile_key": name, "task_key": task,
                    "profile": case["profile"], "task": case["task"], "route": route,
                    "goal_reached": not wrong, "outcome": "SUPPORT_ADMISSION_ABORT_NOT_FALL" if wrong else "GOAL",
                    "source_valid": True, "evidence_valid": True, "source_hashes_stable": True, "error": None,
                    "decisions": decisions, "evidence_json": f"old/{len(records)}.json", "evidence_sha256": "old"})
    return cases, {"records": records, "native_goal_count": 14}


def observation(value=0.):
    return {key: (np.ones(1, dtype=np.int8) if key == "observation_valid" else
                  np.array([1] * 11 + [0] * 26, dtype=np.int8) if key == "action_mask" else
                  np.ones((4, 10), dtype=np.int8) if key == "contacts" else
                  np.full((2,), value, dtype=np.float32)) for key in demos.ACTOR_DTYPES}


def episode(job):
    rows, count = [], 1000
    for step, action in enumerate(job["actions"]):
        row = demos.capture_actor(observation(float(step)), action, observation()["action_mask"])
        row["metadata"] = {k: job[k] for k in (
            "case_index", "trajectory_index", "scope_case", "profile_key", "task_key", "route")} | {"step_index": step}
        row["action_label"] = job["action_labels"][step]
        row["native_outcome"] = {"reward": .25, "terminated": step == 2, "truncated": False,
            "info": {"observation_schema_version": 2, "observation_valid": True, "status": "SUCCESS",
                     "transfer_success": True, "physical_failure": False, "goal_reached": step == 2,
                     "reward_terms": {"valid_transfer": .25}, "action_duration_s": .004}}
        row["pilot"] = {"state_fatigue_reference_checks_passed": True, "action_structurally_admitted": True,
                        "mask_count": 11, "action_index": action, "action_label": row["action_label"],
                        "actor_steps": 2, "native_intervals": 2,
                        "before": {"fatigue": {"hand": {"step_count": count}}},
                        "after": {"fatigue": {"hand": {"step_count": count + 2}}},
                        **{k: False for k in ("physical_failure", "preexecution_rejection", "invalid_action",
                                             "contact_invalid", "large_fall")}}
        count += 2
        rows.append(row)
    return {"metadata": job, "rows": rows, "error": None, "no_samples": True, "goal_reached": True,
            "data_valid": True, "reset_info": {"pilot": {"seed": 101, "source_native_steps": 1000}},
            "pilot_episode": {"evidence_valid": True, "goal_reached": True, "action_count": 3,
                              "source_native_intervals": 1000, "native_intervals": 6, "fatigue_updates": 1006}}


def provenance():
    core = {f"src/file{i}.py": str(i) for i in range(35)}
    current = core | {demos.SUPPORT: "support", demos.PRODUCER: "collector"}
    audited = core | {demos.AUDITOR: "auditor"}
    report = {k: True for k in ("complete", "audit_gate_passed", "mask_nontriviality_passed", "source_hashes_stable",
                               "independent_spawned_workers", "reference_14_goals_4_weak_asymmetric_aborts_preserved")}
    report.update(source_hashes=audited, source_hashes_end=audited.copy(), errors=[])
    versions = {"numpy": "n", "mujoco": "m", "gymnasium": "g"}
    freeze = {"source_hashes": audited.copy(), "owned_file_hashes": {demos.AUDITOR: "auditor"},
              "native_versions": versions.copy(), "routes": json.loads(json.dumps(demos.ROUTES))}
    pilot = {"frozen": {"source_hashes": core | {demos.SUPPORT: "support", "unrelated_trainer": "not-frozen-now"},
                        "dependencies": versions.copy(), "audit_report_sha256": "report"}}
    return [report, freeze, pilot, current, "auditor", "report", versions]


class ProfileDemoTests(unittest.TestCase):
    def test_plan_retains_every_goal_route_and_all_nine_cells(self):
        cases, report = fixture()
        plan = demos.route_plan(report, cases)
        counts = [sum(j["case_index"] == i for j in plan) for i in range(9)]
        self.assertEqual(counts, [2, 2, 2, 2, 1, 1, 2, 1, 1])
        self.assertEqual(len(plan), 14)
        self.assertEqual(sum(len(j["actions"]) for j in plan), 42)
        self.assertEqual([j["route"] for j in plan].count("A"), 7)
        self.assertEqual([j["route"] for j in plan].count("B"), 7)
        self.assertEqual([j["trajectory_index"] for j in plan], list(range(14)))

    def test_plan_is_declared_deterministically_not_old_record_order(self):
        cases, report = fixture()
        plan = demos.route_plan(report, cases)
        report["records"].reverse()
        self.assertEqual(demos.route_plan(report, cases), plan)
        report["records"][0]["decisions"][0]["requested_action"]["index"] = 19
        self.assertEqual(plan[0]["actions"], [0, 1, 2])

    def test_plan_rejects_missing_duplicate_stale_or_changed_coverage(self):
        mutations = [lambda r: r["records"].pop(),
                     lambda r: r["records"].__setitem__(1, copy.deepcopy(r["records"][0])),
                     lambda r: r["records"][0].update(evidence_valid=False),
                     lambda r: r["records"][0].update(source_hashes_stable=False),
                     lambda r: r["records"][0].update(goal_reached=False),
                     lambda r: r["records"][8].update(goal_reached=True),
                     lambda r: r["records"][0].update(profile_key="different")]
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                cases, report = fixture()
                mutate(report)
                with self.assertRaises(ValueError):
                    demos.route_plan(report, cases)

    def test_plan_rejects_relabeling_or_early_goal(self):
        for mutate in (lambda d: d[0]["requested_action"].update(target="different"),
                       lambda d: d[0]["requested_action"].update(index=True),
                       lambda d: d[0]["info"].update(goal_reached=True),
                       lambda d: d[0].update(terminated=True),
                       lambda d: d[0].update(structural_mask_count=1), lambda d: d.pop()):
            cases, report = fixture()
            mutate(report["records"][0]["decisions"])
            with self.assertRaises(ValueError):
                demos.route_plan(report, cases)

    def test_provenance_requires_all_35_core_hashes_and_native_versions(self):
        demos.validate_provenance(*provenance())
        for mutate in (lambda a: a[3].pop("src/file0.py"),
                       lambda a: a[3].update({"src/extra.py": "extra"}),
                       lambda a: a[3].update({"src/file0.py": "changed"}),
                       lambda a: a[0]["source_hashes_end"].update({"src/file0.py": "changed"}),
                       lambda a: a[6].update(mujoco="changed"),
                       lambda a: a[0].update(audit_gate_passed=False)):
            args = provenance()
            mutate(args)
            with self.assertRaises(ValueError):
                demos.validate_provenance(*args)

    def test_provenance_requires_old_producer_and_frozen_support(self):
        for mutate in (lambda a: a.__setitem__(4, "changed-auditor"),
                       lambda a: a.__setitem__(5, "changed-report"),
                       lambda a: a[3].update({demos.SUPPORT: "changed-support"}),
                       lambda a: a[2]["frozen"]["source_hashes"].update({"src/file0.py": "changed"}),
                       lambda a: a[1]["routes"]["A"].reverse()):
            args = provenance()
            mutate(args)
            with self.assertRaises(ValueError):
                demos.validate_provenance(*args)

    def test_freeze_is_narrow_but_guards_core_producer_support_test_evidence(self):
        with TemporaryDirectory() as directory, patch.object(demos, "ROOT", Path(directory)):
            root = Path(directory)
            for name in ("src/core.py", demos.PRODUCER, demos.SUPPORT, demos.TESTS, "old.json", "scripts/other.py"):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("frozen", encoding="utf-8")
            frozen = {"source_hashes": demos.source_hashes(), "test_sha256": demos.file_hash(root / demos.TESTS),
                      "evidence_hashes": {str(root / "old.json"): demos.file_hash(root / "old.json")}}
            (root / "scripts/other.py").write_text("unrelated", encoding="utf-8")
            self.assertTrue(demos.freeze_matches(frozen))
            for name in ("src/core.py", demos.PRODUCER, demos.SUPPORT, demos.TESTS, "old.json"):
                (root / name).write_text("changed", encoding="utf-8")
                self.assertFalse(demos.freeze_matches(frozen), name)
                (root / name).write_text("frozen", encoding="utf-8")

    def test_actor_is_before_action_copy_with_original_dtypes_only(self):
        obs = observation(1.25)
        row = demos.capture_actor(obs, 2, obs["action_mask"])
        for key, dtype in demos.ACTOR_DTYPES.items():
            self.assertEqual(row["obs"][key].dtype, np.dtype(dtype))
            self.assertFalse(np.shares_memory(row["obs"][key], obs[key]))
        obs["qpos"][:] = 99.
        np.testing.assert_array_equal(row["obs"]["qpos"], [1.25, 1.25])
        self.assertEqual(set(row), {"obs", "mask", "action"})
        self.assertEqual(row["mask"].dtype, np.bool_)
        self.assertIs(type(row["action"]), int)

    def test_actor_rejects_broken_states_masks_labels_metadata_and_casts(self):
        for mutate, action in ((lambda o: o.update(route=np.zeros(1, dtype=np.float32)), 0),
                               (lambda o: o["observation_valid"].fill(0), 0),
                               (lambda o: o["qpos"].fill(np.nan), 0),
                               (lambda o: o.update(qpos=o["qpos"].astype(np.float64)), 0),
                               (lambda o: o["contacts"].fill(2), 0),
                               (lambda o: o["action_mask"].fill(0), 0),
                               (lambda o: None, 12), (lambda o: None, True), (lambda o: None, 1.)):
            obs = observation()
            mutate(obs)
            with self.assertRaises(ValueError):
                demos.capture_actor(obs, action, obs["action_mask"])
        with self.assertRaises(ValueError):
            demos.capture_actor(observation(), 0, np.ones(37, dtype=bool))

    def test_dataset_preserves_42_choices_order_shapes_dtypes_and_no_metadata_features(self):
        cases, report = fixture()
        plan = demos.route_plan(report, cases)
        episodes = [episode(j) for j in plan]
        arrays = demos.dataset_arrays(list(reversed(episodes)), plan)
        self.assertEqual(set(arrays), {"obs__" + k for k in demos.ACTOR_DTYPES}
                         | {"actions", "masks", "case_index", "trajectory_index", "step_index"})
        self.assertEqual(arrays["masks"].shape, (42, 37))
        self.assertEqual(arrays["masks"].dtype, np.bool_)
        np.testing.assert_array_equal(arrays["masks"].sum(axis=1), np.full(42, 11))
        for key in ("actions", "case_index", "trajectory_index", "step_index"):
            self.assertEqual(arrays[key].shape, (42,))
            self.assertEqual(arrays[key].dtype, np.int64)
        for key, dtype in demos.ACTOR_DTYPES.items():
            self.assertEqual(arrays["obs__" + key].dtype, np.dtype(dtype))
        np.testing.assert_array_equal(arrays["step_index"], np.tile([0, 1, 2], 14))
        np.testing.assert_array_equal(arrays["trajectory_index"], np.repeat(np.arange(14), 3))
        self.assertFalse(demos.LIMITATIONS.get("generalization", False))

    def test_episode_rejects_early_abort_goal_or_native_count_corruption(self):
        cases, report = fixture()
        job = demos.route_plan(report, cases)[0]
        demos.validate_episode(episode(job), job)
        for mutate in (lambda e: e["rows"].pop(), lambda e: e.update(goal_reached=False),
                       lambda e: e.update(no_samples=False),
                       lambda e: e["rows"][0]["native_outcome"].update(terminated=True),
                       lambda e: e["rows"][0]["native_outcome"]["info"].update(goal_reached=True),
                       lambda e: e["rows"][0]["pilot"].update(state_fatigue_reference_checks_passed=False),
                       lambda e: e["rows"][0]["pilot"]["before"]["fatigue"]["hand"].update(step_count=0),
                       lambda e: e["pilot_episode"].update(fatigue_updates=3),
                       lambda e: e["rows"][0].update(action=3)):
            value = episode(job)
            mutate(value)
            with self.assertRaises(ValueError):
                demos.validate_episode(value, job)
        episodes = [episode(j) for j in demos.route_plan(report, cases)]
        episodes[-1] = copy.deepcopy(episodes[0])
        with self.assertRaises(ValueError):
            demos.dataset_arrays(episodes, demos.route_plan(report, cases))

    def test_exclusive_npz_is_lossless_and_cannot_overwrite(self):
        cases, report = fixture()
        plan = demos.route_plan(report, cases)
        arrays = demos.dataset_arrays([episode(j) for j in plan], plan)
        with TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                demos.main(["--output", directory, "--workers", "4"])
            path = Path(directory) / "dataset.npz"
            demos.save_dataset(path, arrays)
            digest = demos.file_hash(path)
            with self.assertRaises(FileExistsError):
                demos.save_dataset(path, arrays)
            self.assertEqual(demos.file_hash(path), digest)
            with np.load(path, allow_pickle=False) as loaded:
                for key, value in arrays.items():
                    self.assertEqual(loaded[key].dtype, value.dtype)
                    self.assertEqual(loaded[key].tobytes(), value.tobytes())

    def test_collection_copies_returned_observations_and_never_switches_routes(self):
        cases, report = fixture()
        job = demos.route_plan(report, cases)[0]
        template = episode(job)
        calls = []

        class FakePilot:
            def __init__(self, **kwargs):
                calls.append(kwargs)
                self.case = SimpleNamespace(name=job["scope_case"])
                self.env = SimpleNamespace(unwrapped=SimpleNamespace(
                    timestep=.002, model=SimpleNamespace(opt=SimpleNamespace(timestep=.002)), fatigue_enabled=True,
                    record_samples=False, max_actions=12, max_time_s=120., execution_mode="training",
                    last_transfer={"diagnostics": {"per_tick_rows": []}}))
                self.obs, self.number = observation(), 0

            def reset(self):
                return self.obs, template["reset_info"]

            def action_masks(self):
                return self.obs["action_mask"].astype(bool)

            def action_index(self, limb, target):
                return list(demos.ROUTES[job["route"]]).index((limb, target))

            def step(self, action):
                calls.append(action)
                row = template["rows"][self.number]
                self.number += 1
                self.obs["qpos"][:] = self.number
                native = row["native_outcome"]
                info = native["info"] | {"pilot": row["pilot"]}
                if self.number == 3:
                    info["pilot_episode"] = template["pilot_episode"]
                return self.obs, native["reward"], native["terminated"], native["truncated"], info

            def close(self):
                calls.append("close")

        modules = {"scripts.ppo_pilot_support": SimpleNamespace(PilotEnv=FakePilot,
                       action_label=lambda env, action: job["action_labels"][action]),
                   "boulder_v1.schema": SimpleNamespace(Limb=lambda limb: limb)}
        with patch.dict("sys.modules", modules), patch.object(demos, "check_freeze"):
            value = demos.collect_episode(job, {})
        self.assertTrue(value["data_valid"], value["error"])
        self.assertEqual(calls, [{"training": False, "case_index": 0, "seed": 101}, 0, 1, 2, "close"])
        for step, row in enumerate(value["rows"]):
            np.testing.assert_array_equal(row["obs"]["qpos"], [step, step])
        calls.clear()
        template["rows"][0]["native_outcome"]["terminated"] = True
        with patch.dict("sys.modules", modules), patch.object(demos, "check_freeze"):
            value = demos.collect_episode(job, {})
        self.assertFalse(value["data_valid"])
        self.assertFalse(value["goal_reached"])
        self.assertEqual(len(value["rows"]), 1)
        self.assertEqual(calls, [{"training": False, "case_index": 0, "seed": 101}, 0, "close"])


if __name__ == "__main__":
    unittest.main()
