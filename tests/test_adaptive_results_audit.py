"""Offline-only guards: synthetic receipts, no native execution or actor loading."""
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import audit_adaptive_results as audit
from scripts import evaluate_adaptive_policies as policy
from scripts import strategy_support as support
from tests import test_adaptive_discovery as fixtures


def seal(value):
    value.pop("payload_sha256", None)
    value["payload_sha256"] = audit.value_sha(value)
    return value


def sample(arm="bc_true", robust=True):
    """Adapt the existing value-only reference fixture, never a native producer."""
    reference = fixtures.manifest()
    job = fixtures.study.job_specs(reference, "discover")[0]
    case = job["case"]
    case["profile"].update(grip_capacity=425., grip_fatigue_rate=.05, grip_recovery_rate=.05)
    bank = {"cases": [{"case_id": case["id"], "case": case, "robust": robust,
        "preferred_routes": ["A"] if robust else [], "validation_status": "ROBUST_SINGLE_RECIPE" if robust else "INCONCLUSIVE",
        "reference_summary": {k: {"goal": k == "A"} for k in "ABCD"}}],
        "case_ids": [case["id"]], "recipe_definitions": support.ROUTES}
    common = {"benchmark": bank, "checkpoints": {p: {"decisions": n, "sha256": p + "-synthetic"}
        for p, n in (("bc", 0), ("ppo", 256))}}
    common["checkpoints"]["bc"].update(actor_sha256="a" * 64, critic_sha256="b" * 64)
    native_job = {**job, "seed": 9401}
    record = fixtures.result(native_job, goal=True)
    record.update(identity=policy.identity(common, (arm, 0, 9401)), label=arm, max_requests=12,
        stop_on_rejection=False, error=None, checkpoint_loaded_timesteps=0 if arm.startswith("bc_") else 256,
        checkpoint_parameter_hashes={"actor_sha256": "a" * 64, "critic_sha256": "b" * 64, "policy_sha256": "c" * 64})
    record["source_quality"] = {k: deepcopy(v) for k, v in record["quality"].items() if k != "actions"}
    record["episode"].update(large_fall=False, com_gain_m=.09, pelvis_gain_m=.09)
    decisions = []
    from scripts.probe_profile_policy import ACTION_LABELS
    for i, row in enumerate(record["traces"]):
        row["post_execution"] = {"terminal_phase": "SETTLE", "scope": "synthetic post-execution only"}
        raw = {k: np.asarray(v, dtype=np.int8 if k in policy.old.BINARY_KEYS else np.float32)
               for k, v in row["observation"].items()}
        variant = arm.split("_", 1)[1] if arm != "quality_only" else "true"
        changed = raw if variant == "true" else getattr(support, variant)(raw)
        row["actor_observation"] = {k: v.tolist() for k, v in changed.items()}
        row["actor_observation_sha256"] = audit.value_sha(row["actor_observation"])
        probabilities = np.zeros(37)
        probabilities[row["action_index"]] = 1.
        masses = {k: float(probabilities[ACTION_LABELS.index(f"{moves[0][0]}:{moves[0][1]}")])
                  for k, moves in support.ROUTES.items()} if i == 0 else None
        decisions.append({"decision": i, "raw_observation": row["observation"], "actor_observation": row["actor_observation"],
            "action_index": row["action_index"], "mask": row["mask"], "log_choice_probability": 0.,
            "source_recipe_first_action_mass": masses, "source_A_B_sum": masses["A"] + masses["B"] if masses else None,
            "exact_demo_matches": [], "profile_triplet_novel": True,
            **policy.old.probability_diagnostics(probabilities, row["mask"])})
    record["policy_decisions"] = decisions
    record["recipe_signature"] = policy.recipe_signature(record["traces"], support.ROUTES)
    record["preferred_recipe"] = True if robust else None
    demos = {k: np.zeros((42, *shape), dtype=np.int8 if k in policy.old.BINARY_KEYS else np.float32)
             for k, shape in policy.old.SHAPES.items()}
    return common, seal(record), demos


class ProvenanceTests(unittest.TestCase):
    def test_import_is_lazy_and_never_imports_models_or_native(self):
        code = ("import sys; from scripts import audit_adaptive_results; "
                "assert not any(n in sys.modules for n in ('numpy','mujoco','torch','sb3_contrib','boulder_v1'))")
        result = subprocess.run([sys.executable, "-B", "-c", code], cwd=audit.ROOT,
                                capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_only_exact_pinned_git_commit_can_be_resolved(self):
        self.assertEqual(audit.resolve_producer(audit.ROOT, "6e03a90"), audit.PRODUCER_COMMIT)
        for ref in ("HEAD", "main", "2a8deb7", "6e03a90:other", "f" * 40):
            with self.subTest(ref=ref), self.assertRaisesRegex(ValueError, "pinned"):
                audit.resolve_producer(audit.ROOT, ref)

    def test_two_explicit_historical_files_bind_exact_git_bytes_only(self):
        with TemporaryDirectory(dir="/tmp/opencode") as name:
            root = Path(name)
            (root / "scripts").mkdir()
            (root / "tests").mkdir()
            original = b"original producer\n"
            expected = hashlib.sha256(original).hexdigest()
            paths = [root / n for n in audit.HISTORICAL_FILES]
            for path in paths:
                path.write_bytes(b"publication fix\n")
            with patch.object(audit, "git_blob", return_value=original) as blob:
                actual, historical = audit.verify_frozen_files({str(p): expected for p in paths}, root, audit.PRODUCER_COMMIT)
            self.assertEqual(blob.call_count, 2)
            self.assertEqual(len(actual), 2)
            self.assertEqual(len(historical), 2)
            self.assertTrue(all(r["git_blob_sha256"] == r["frozen_sha256"] == expected for r in historical))
            with patch.object(audit, "git_blob", return_value=b"not the frozen producer"), self.assertRaisesRegex(ValueError, "blob/hash"):
                audit.verify_frozen_files({str(paths[0]): expected}, root, audit.PRODUCER_COMMIT)

    def test_support_core_dataset_and_checkpoint_drift_have_no_waiver(self):
        with TemporaryDirectory(dir="/tmp/opencode") as name:
            root = Path(name)
            for leaf in ("strategy_support.py", "validate_adaptive_strategies.py", "rl_env.py", "dataset.npz", "bc.zip"):
                path = root / leaf
                path.write_bytes(b"drift")
                with self.subTest(leaf=leaf), patch.object(audit, "git_blob") as blob, self.assertRaisesRegex(ValueError, "Frozen input changed"):
                    audit.verify_frozen_files({str(path): hashlib.sha256(b"original").hexdigest()}, root, audit.PRODUCER_COMMIT)
                blob.assert_not_called()

    def test_helper_bodies_and_bindings_not_whole_publisher_are_pinned(self):
        original = audit.git_blob(audit.ROOT, audit.PRODUCER_COMMIT, audit.HISTORICAL_FILES[0]).decode()
        changed_main = original.replace("def main(argv=None):", "def main(argv=None):\n    publication_fix = True")
        self.assertEqual(set(audit.verify_helper_sources(changed_main, original)), set(audit.HELPERS))
        for changed in (original.replace("return record\n", "return {}\n"),
                        original.replace("SEEDS = (9401, 9402, 9403, 9404)", "SEEDS = (1, 2, 3, 4)")):
            with self.assertRaisesRegex(ValueError, "helper"):
                audit.verify_helper_sources(changed, original)

    def test_json_rejects_nonfinite_overflow_and_duplicate_keys(self):
        with TemporaryDirectory(dir="/tmp/opencode") as name:
            path = Path(name) / "bad.json"
            for content in ('{"x":NaN}', '{"x":Infinity}', '{"x":1e999}', '{"x":1,"x":2}'):
                path.write_text(content)
                with self.subTest(content=content), self.assertRaises(ValueError):
                    audit.read_json(path)

    def test_tree_snapshot_detects_new_bytes_and_refuses_symlinks_and_lock(self):
        with TemporaryDirectory(dir="/tmp/opencode") as name:
            root = Path(name)
            path = root / "receipt.json"
            path.write_text("original")
            before = audit.tree_snapshot(root)
            path.write_text("changed")
            self.assertNotEqual(audit.tree_snapshot(root), before)
            (root / "alias").symlink_to(path)
            with self.assertRaisesRegex(ValueError, "symlink"):
                audit.tree_snapshot(root)
            (root / "alias").unlink()
            (root / "execution.lock").write_text("123")
            with self.assertRaisesRegex(ValueError, "active"):
                audit.tree_snapshot(root)

    def test_reference_native_file_is_exact_producer_serialization(self):
        with TemporaryDirectory(dir="/tmp/opencode") as name:
            root = Path(name)
            path = root / "jobs" / "job-00" / "native.json"
            path.parent.mkdir(parents=True)
            receipt = {"job": {"id": "job-00"}, "result": {"complete": True}}
            path.write_text(json.dumps(receipt["result"], sort_keys=True, indent=2) + "\n")
            audit.verify_reference_files(root, [receipt])
            path.write_text(json.dumps(receipt["result"]))
            with self.assertRaisesRegex(ValueError, "serialization"):
                audit.verify_reference_files(root, [receipt])

    def test_root_drift_fails_before_helpers_or_snapshots(self):
        with TemporaryDirectory(dir="/tmp/opencode") as name:
            root = Path(name)
            study, run = root / "outputs/study", root / "outputs/policy"
            for path in (study, run):
                path.mkdir(parents=True)
                (path / "manifest.json").write_text(json.dumps({"active_source_root": "/wrong", "output_root": str(path)}))
            with patch.object(audit, "resolve_producer", return_value=audit.PRODUCER_COMMIT), self.assertRaisesRegex(ValueError, "root drift"):
                audit.audit(study, run, "6e03a90", root=root)


class EpisodeTests(unittest.TestCase):
    def test_genuine_record_and_nonidentity_bundle_are_value_only(self):
        for arm in ("bc_true", "bc_profile_only_nominal", "bc_capability_bundle_nominal"):
            common, record, demos = sample(arm)
            with patch.object(support, "execute_episode", side_effect=AssertionError("native forbidden")), \
                    patch.object(policy, "EvaluationPolicy", side_effect=AssertionError("actor forbidden")):
                result = audit.validate_policy_record(record, common, policy, demos)
            self.assertEqual(len(result["raw_hashes"]), 3)
            self.assertEqual(result["nonidentity_actor_inputs"], 3 if "bundle" in arm else 0)

    def test_inconclusive_preference_is_none_not_false_or_true(self):
        common, record, demos = sample(robust=False)
        audit.validate_policy_record(record, common, policy, demos)
        for value in (True, False):
            record["preferred_recipe"] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "preference"):
                audit.validate_policy_record(seal(record), common, policy, demos)

    def test_resealed_metadata_cannot_forge_physics_or_ground_truth(self):
        mutations = {
            "timestep": lambda r: r.update(timestep_s=.001),
            "replay": lambda r: r.update(native_replayed=True),
            "case": lambda r: r["case"].update(category="mutant"),
            "source": lambda r: r["source"].update(seed=1),
            "counter": lambda r: r.update(checkpoint_loaded_timesteps=False),
            "boolean": lambda r: r["traces"][0].update(transfer_success=1),
            "false_goal": lambda r: r["traces"][-1].update(transfer_success=False),
            "fatigue": lambda r: r["traces"][1]["after"]["fatigue"]["LEFT_HAND"].update(step_count=0),
            "actor": lambda r: r["policy_decisions"][0]["actor_observation"]["qvel"].__setitem__(0, .5),
            "mask": lambda r: r["policy_decisions"][0]["mask"].__setitem__(0, True),
            "readiness": lambda r: r["quality"]["actions"]["completion_readiness"].update(duration_s=.1),
            "reference": lambda r: r["quality"]["actions"]["completion_readiness"].update(reference_matches_final=False),
            "preference": lambda r: r.update(preferred_recipe=False),
            "signature": lambda r: r["recipe_signature"].update(chosen_recipe="B"),
            "return": lambda r: r["episode"].__setitem__("return", 99.),
        }
        for name, mutate in mutations.items():
            common, record, demos = sample()
            mutate(record)
            with self.subTest(name=name), self.assertRaises((ValueError, RuntimeError)):
                audit.validate_policy_record(seal(record), common, policy, demos)

    def test_typed_raw_input_and_exact_training_overlap_fail_closed(self):
        common, record, demos = sample()
        raw = record["policy_decisions"][0]["raw_observation"]
        overlap = {k: np.repeat(np.asarray(v, dtype=np.int8 if k in policy.old.BINARY_KEYS else np.float32)[None], 42, axis=0)
                   for k, v in raw.items()}
        with self.assertRaisesRegex(ValueError, "overlap"):
            audit.validate_policy_record(record, common, policy, overlap)
        record["policy_decisions"][1]["raw_observation"]["qvel"][0] = .1234567890123
        with self.assertRaisesRegex(ValueError, "typed"):
            audit.validate_policy_record(seal(record), common, policy, demos)

    def test_receipt_hash_identity_counter_and_probabilities_validate_before_summary(self):
        common, record, _ = sample()
        with TemporaryDirectory(dir="/tmp/opencode") as name:
            path = Path(name) / "episode.json"
            for kind in ("valid", "counter", "probability", "identity", "policy", "payload"):
                r = deepcopy(record)
                if kind == "counter":
                    r["checkpoint_loaded_timesteps"] = 256
                elif kind == "probability":
                    r["policy_decisions"][0]["masked_probabilities"][r["traces"][0]["action_index"]] = .5
                elif kind == "identity":
                    r["identity"]["seed"] = 9402
                elif kind == "policy":
                    r["identity"]["arm"] = "ppo_true"
                seal(r)
                if kind == "payload":
                    r["payload_sha256"] = "0" * 64
                path.write_text(json.dumps(r))
                if kind == "valid":
                    policy.resume_episode(path, record["identity"], audit.file_sha(path))
                else:
                    with self.subTest(kind=kind), self.assertRaises(RuntimeError):
                        policy.resume_episode(path, record["identity"], audit.file_sha(path))
            path.write_text(json.dumps(record))
            with self.assertRaisesRegex(RuntimeError, "SHA"):
                policy.resume_episode(path, record["identity"], "0" * 64)

    def test_ledger_payload_mutation_is_not_accepted(self):
        ledger = seal({"dispatched": {"episode": {"state": "recorded"}}, "wall_spent_s": 10800.})
        audit.payload_check(ledger)
        ledger["dispatched"]["episode"]["state"] = "dispatched"
        with self.assertRaisesRegex(ValueError, "checksum"):
            audit.payload_check(ledger)

    def test_resealed_missing_extra_or_unconfirmed_ledger_never_loads_episodes(self):
        common, _, demos = sample()
        common["benchmark"]["cases"] *= 4
        common["jobs"] = [list(j) for j in policy.job_matrix(common["benchmark"])]
        common["seeds"] = list(policy.SEEDS)
        entries = {policy.old.episode_key(j): {"state": "recorded", "job": list(j), "file_sha256": "a" * 64}
                   for j in policy.job_matrix(common["benchmark"])}
        with TemporaryDirectory(dir="/tmp/opencode") as name:
            root = Path(name)
            (root / "episodes").mkdir()
            for key in entries:
                (root / "episodes" / f"{key}.json").write_text("{}")
            for kind in ("missing", "extra", "unconfirmed", "foreign_job"):
                changed = deepcopy(entries)
                first = next(iter(changed))
                if kind == "missing":
                    changed.pop(first)
                elif kind == "extra":
                    changed["foreign"] = deepcopy(changed[first])
                elif kind == "unconfirmed":
                    changed[first]["state"] = "dispatched"
                else:
                    changed[first]["job"][2] = 9999
                ledger = seal({"manifest_sha256": audit.value_sha(common), "wall_reserved_s": 0., "dispatched": changed,
                               "wall_spent_s": 10800., "observed_wall_s_before_seal": 6445., "peak_rss_bytes": 1})
                (root / "execution.json").write_text(json.dumps(ledger))
                with self.subTest(kind=kind), patch.object(policy, "resume_episode") as resume, self.assertRaises(ValueError):
                    audit.verify_policy_run(root, common, policy, demos)
                resume.assert_not_called()

    def test_summary_preserves_robust_denominator_and_zero_paired_deltas(self):
        common, record, _ = sample()
        common["seeds"] = list(policy.SEEDS)
        common["scientific_tiers"] = {"robust_profile_crossover_count": 0}
        records, novelty = [], []
        for arm in policy.ARMS:
            for seed in ([9401] if arm == "quality_only" else policy.SEEDS):
                row = deepcopy(record)
                row["identity"].update(arm=arm, seed=seed)
                records.append(row)
                novelty.append({"raw_hashes": ["a", "b", "c"], "nonidentity_actor_inputs": 0})
        cells = [{"arm": arm, "n": 1 if arm == "quality_only" else 4, "goals": 1 if arm == "quality_only" else 4,
                  "preferred_recipe_count": 1 if arm == "quality_only" else 4,
                  "preferred_recipe_labeled_denominator": 1 if arm == "quality_only" else 4} for arm in policy.ARMS]
        rebuilt = {"per_case_policies": cells, "paired_comparisons": [{"quality_only_matches": True}],
                   "incremental_profile_benefit": "not established"}
        result = audit.research_summary(common, records, novelty, rebuilt)
        self.assertEqual(result["paired_episode_count"], 16)
        self.assertTrue(result["paired_all_outcome_deltas_zero"])
        self.assertTrue(result["paired_all_saved_inputs_and_physics_exact"])
        self.assertEqual(result["arms"]["bc_true"]["labeled_denominator"], 4)


class PublicationTests(unittest.TestCase):
    def test_existing_study_policy_and_any_existing_output_are_never_overwritten(self):
        for target in ("outputs/adaptive-strategy-study-v2", "outputs/adaptive-strategy-policy-evaluation"):
            with self.subTest(target=target), patch.object(audit, "audit") as run, patch("sys.stderr", new=io.StringIO()):
                status = audit.main(["--study", "outputs/adaptive-strategy-study-v2", "--policy-run",
                    "outputs/adaptive-strategy-policy-evaluation", "--producer-commit", "6e03a90", "--output", target])
            self.assertEqual(status, 1)
            run.assert_not_called()

    def test_exclusive_publication_keeps_original_completion_and_timing_warning(self):
        report = {"episode_evidence_complete": True, "original_run_complete": False,
                  "runtime_certification": "UNCONFIRMED_FINAL_PUBLICATION", "new_native_steps": 0}
        with TemporaryDirectory(prefix="offline-audit-test-", dir=audit.ROOT / "outputs") as name:
            output = Path(name)
            output.rmdir()
            args = ["--study", "outputs/adaptive-strategy-study-v2", "--policy-run", "outputs/adaptive-strategy-policy-evaluation",
                    "--producer-commit", "6e03a90", "--output", str(output)]
            with patch.object(audit, "audit", return_value=report), patch.object(audit, "markdown", return_value="offline\n"), \
                    patch("sys.stdout", new=io.StringIO()):
                self.assertEqual(audit.main(args), 0)
            self.assertEqual(audit.read_json(output / "report.json"), report)
            before = audit.tree_snapshot(output)
            with patch.object(audit, "audit") as run, patch("sys.stderr", new=io.StringIO()):
                self.assertEqual(audit.main(args), 1)
            run.assert_not_called()
            self.assertEqual(audit.tree_snapshot(output), before)

    def test_failed_verification_creates_no_report_directory(self):
        with TemporaryDirectory(prefix="offline-audit-test-", dir=audit.ROOT / "outputs") as name:
            output = Path(name)
            output.rmdir()
            with patch.object(audit, "audit", side_effect=ValueError("corrupt evidence")), patch("sys.stderr", new=io.StringIO()):
                self.assertEqual(audit.main(["--study", "outputs/adaptive-strategy-study-v2", "--policy-run",
                    "outputs/adaptive-strategy-policy-evaluation", "--producer-commit", "6e03a90", "--output", str(output)]), 1)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
