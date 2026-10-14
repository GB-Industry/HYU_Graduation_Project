"""Fast gate/accounting tests. Synthetic fixtures are never native evidence."""
from contextlib import redirect_stderr, redirect_stdout
import copy
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import MappingProxyType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from scripts import validate_scope_readiness as validator
from scripts import audit_observation_reference as observation_audit


HASHES = {"src/boulder_v1/rl_env.py": "schema2", "src/boulder_v1/pretraining.py": "finite",
          "src/boulder_v1/grasp.py": "native", "src/boulder_v1/runtime.py": "hinges"}
HASHES.update({"scripts/" + name: "producer-" + name
               for producers in validator.PRODUCERS.values() for name in producers})


def bank_fixture():
    records = []
    for case in validator.scope_cases():
        for route in validator.ROUTES:
            # Test data only: mimic B0's four wrong-side support-admission failures.
            failed = (case.profile.grip_capacity == 425. and
                (case.task_name, route) in (("left_grip_easy", "A"), ("right_grip_easy", "B")))
            records.append({"kind": "FRESH_NATIVE_SCOPE_A_WITNESS", "profile_key": case.profile.name,
                "task_key": case.task_name, "scope_case": case.name, "external_route": route,
                "source_valid": True, "evidence_valid": True, "native_steps_including_source": 2000,
                "source_hashes_stable_during_run": True, "source_hashes": HASHES.copy(),
                "goal_reached": not failed, "native_trajectory_sha256": "native-exact"})
    return {"records": records, "source_hashes": HASHES.copy(), "metadata": validator.scope_metadata(),
            "source_hashes_stable_during_run": True}


def gate_fixture():
    groups = []
    for workers in (1, 4):
        episodes = [{"actions": [{}] * 8, "evidence_valid": True, "expected_outcome_verified": True,
                     "source_hashes_stable": True} for _ in range(12)]
        groups.append({"workers": workers, "accepted": True, "complete": True, "independent_pids": True,
            "episodes": workers * 12, "decisions": workers * 96,
            "worker_results": [{"results": copy.deepcopy(episodes)} for _ in range(workers)],
            "future_decision_budget_hours_25pct_reserve": {"128": .137, "256": .275, "1024": 1.1}})
    mixed = {"accepted": True, "complete": True, "source_hashes_stable": True,
             "source_hashes": HASHES.copy(), "groups": groups}
    observation = {"observation_schema_version": 2, "strict_markov_completeness_claimed": False,
        "source_hashes": HASHES.copy(), "source_hashes_stable_during_run": True,
        "schema": {"control_reference": {"shape": [32]}, "warmstart": {"shape": [31]}},
        "reference_alias": {"old_observation_exact_alias": True, "physical_info_exactly_equal": True,
            "alternate_static_admitted": True, "live_native_model_and_fatigue_unchanged": True,
            "fixed_contact_targets_unchanged": True, "native_integration_steps": 0,
            "largest_torque_delta_Nm": 4.8, "control_reference_max_delta": .049}}
    historical = {p: h for p, h in HASHES.items() if
                  (p.startswith("src/") and not p.endswith("pretraining.py")) or p == "scripts/benchmark_rollouts.py"}
    historical["src/boulder_v1/rl_env.py"] = "schema1"
    modes = {"accepted": True, "trajectory_equivalence": True, "source_hashes_stable": True,
        "source_hashes": historical, "profiles": [{"mode": mode, "ledger": ledger, "accepted": True,
            "native_trajectory_sha256": "native-exact"}
            for mode, ledger in (("audited", True), ("audited", False), ("training", False))]}
    preservation = {"passed": True, "authority_acceptance": True, "negative_acceptance": True,
        "source_hashes_stable_during_run": True, "suite": "all", "native_episode_count": 14, "errors": [],
        "runs": [{"accepted": True}] * 14,
        "provenance": {"modules": {"boulder_v1." + Path(p).stem: {"sha256": h}
                                    for p, h in HASHES.items() if p.startswith("src/")},
            "validator_sha256": HASHES["scripts/validate_ascent.py"],
            "audit_dependencies": {name: HASHES["scripts/" + name]
                                   for name in validator.PRODUCERS["preservation"][1:]}}}
    return {"coverage": bank_fixture(), "mixed": mixed, "observation": observation, "modes": modes,
            "preservation": preservation, "morphology": {}, "current_hashes": HASHES.copy()}


class CoverageTests(unittest.TestCase):
    def test_exact_nine_cells_eighteen_native_witnesses_observed_fourteen_goals(self):
        result = validator.analyze_coverage(bank_fixture()["records"])
        self.assertTrue(result["native_bank_complete"])
        self.assertTrue(result["all_nine_cells_have_goal"])
        self.assertTrue(result["observed_fresh_14_goals"])
        self.assertEqual(result["native_goal_count"], 14)
        self.assertEqual(len(result["cells"]), 9)
        self.assertTrue(all(cell["witnesses"] == 2 for cell in result["cells"].values()))
        self.assertFalse(result["training_ready"] or result["training_authorized"] or result["training_started"])

    def test_goal_count_is_observed_not_a_hardcoded_readiness_requirement(self):
        records = bank_fixture()["records"]
        for record in records:
            record["goal_reached"] = True
        result = validator.analyze_coverage(records)
        self.assertEqual(result["native_goal_count"], 18)
        self.assertTrue(result["all_nine_cells_have_goal"])
        self.assertFalse(result["observed_fresh_14_goals"])

    def test_fourteen_goals_do_not_cover_a_missing_cell(self):
        records = bank_fixture()["records"]
        for record in records[:2]:
            record["goal_reached"] = False
        records[8]["goal_reached"] = records[10]["goal_reached"] = True
        self.assertFalse(validator.analyze_coverage(records)["all_nine_cells_have_goal"])

    def test_missing_duplicate_replayed_or_zero_native_records_never_pass(self):
        for mutate in (lambda rows: rows.pop(), lambda rows: rows.append(rows[0]),
                       lambda rows: rows.__setitem__(1, rows[0]),
                       lambda rows: rows[0].update(kind="ARCHIVED_NATIVE_MEASUREMENTS"),
                       lambda rows: rows[0].update(native_steps_including_source=1000),
                       lambda rows: rows[0].update(source_valid=False),
                       lambda rows: rows[0].update(evidence_valid=False),
                       lambda rows: rows[0].update(source_hashes_stable_during_run=False)):
            records = bank_fixture()["records"]
            mutate(records)
            self.assertFalse(validator.analyze_coverage(records)["all_nine_cells_have_goal"])


class ReadinessTests(unittest.TestCase):
    def test_all_gates_and_owner_attestation_promote_only_scope_a_not_authorization(self):
        result = validator.assess(**gate_fixture(), regressions_passed=True)
        self.assertTrue(result["training_ready"], result["blockers"])
        self.assertTrue(result["scopes"]["A"]["training_ready"])
        self.assertFalse(result["scopes"]["B"]["training_ready"])
        self.assertFalse(result["training_authorized"] or result["training_started"])
        self.assertEqual(result["mixed_readout"]["episodes"], 60)
        self.assertEqual(result["mixed_readout"]["decisions"], 480)

    def test_default_never_claims_owner_regressions_or_contract_tests_were_run(self):
        result = validator.assess(**gate_fixture())
        self.assertFalse(result["training_ready"])
        self.assertEqual(set(result["blockers"]), {"ContractTestsOwnerAttested", "FinalGate_FullCase"})

    def test_missing_evidence_aggregate_booleans_or_stale_native_sources_fail_closed(self):
        changes = (
            lambda f: f["coverage"]["records"].pop(),
            lambda f: f["coverage"].update(source_hashes_stable_during_run=False),
            lambda f: f["coverage"]["records"][0]["source_hashes"].update({"src/boulder_v1/grasp.py": "stale"}),
            lambda f: f["mixed"]["groups"][0]["worker_results"][0]["results"][0].update(evidence_valid=False),
            lambda f: f["mixed"]["groups"][1].update(decisions=385),
            lambda f: f["mixed"].update(groups=[]),
            lambda f: f["observation"]["reference_alias"].update(live_native_model_and_fatigue_unchanged=False),
            lambda f: f["observation"].update(strict_markov_completeness_claimed=True),
            lambda f: f["modes"]["profiles"][2].update(native_trajectory_sha256="different"),
            lambda f: f["modes"]["source_hashes"].update({"src/boulder_v1/runtime.py": "new-gains"}),
            lambda f: f["preservation"].update(source_hashes_stable_during_run=False),
            lambda f: f["preservation"].update(native_episode_count=13),
            lambda f: f["preservation"]["runs"][0].update(accepted=False),
            lambda f: f["coverage"]["metadata"]["scopes"]["A"]["profiles"][validator.STRONG].update(grip_fatigue_rate=.2),
        )
        for mutate in changes:
            fixture = gate_fixture()
            mutate(fixture)
            result = validator.assess(**fixture, regressions_passed=True)
            self.assertFalse(result["training_ready"], mutate)
            self.assertFalse(result["scopes"]["B"]["training_ready"])

    def test_historical_preservation_is_labeled_and_does_not_replace_fresh_full_cli(self):
        fixture = gate_fixture()
        modules = fixture["preservation"]["provenance"]["modules"]
        modules.pop("boulder_v1.pretraining")
        modules["boulder_v1.rl_env"]["sha256"] = "schema1"
        result = validator.assess(**fixture, regressions_passed=True)
        self.assertFalse(result["training_ready"])
        self.assertEqual(result["blockers"], ["Stage53Preservation"])
        self.assertFalse(result["preservation_readout"]["passed"])
        self.assertFalse(result["preservation_readout"]["provenance_current"])
        self.assertTrue(result["preservation_readout"]["historical_not_new_run"])
        self.assertTrue(result["preservation_readout"]["fresh_full_cli_required"])

    def test_observation_requires_current_source_and_producer_and_explicit_stability(self):
        changes = (
            lambda o: o.pop("source_hashes"),
            lambda o: o.pop("source_hashes_stable_during_run"),
            lambda o: o.update(source_hashes_stable_during_run=False),
            lambda o: o["source_hashes"].update({"src/boulder_v1/rl_env.py": "schema1"}),
            lambda o: o["source_hashes"].pop("scripts/audit_observation_reference.py"),
            lambda o: o["source_hashes"].update({"scripts/audit_observation_reference.py": "old-audit"}),
        )
        for mutate in changes:
            fixture = gate_fixture()
            mutate(fixture["observation"])
            with self.subTest(mutation=mutate):
                result = validator.assess(**fixture, regressions_passed=True)
                self.assertFalse(result["training_ready"])
                self.assertFalse(result["gates"]["ObservationAliasMitigatedSchema2"])
                self.assertFalse(result["gates"]["ModeEquivalenceNativeSHA"])

    def test_changed_or_missing_collectors_and_current_provenance_fail_closed(self):
        for kind, gate in (("coverage", "NativeBankEvery9CellsHasGoal"), ("mixed", "MixedAll60Accepted480Decisions"),
                           ("observation", "ObservationAliasMitigatedSchema2"), ("modes", "ModeEquivalenceNativeSHA")):
            for name in validator.PRODUCERS[kind]:
                path = "scripts/" + name
                for missing in (False, True):
                    fixture = gate_fixture()
                    if missing:
                        fixture[kind]["source_hashes"].pop(path)
                    else:
                        fixture["current_hashes"][path] = "changed-collector"
                    with self.subTest(kind=kind, producer=name, missing=missing):
                        result = validator.assess(**fixture, regressions_passed=True)
                        self.assertFalse(result["training_ready"])
                        self.assertFalse(result["gates"][gate])
        fixture = gate_fixture()
        fixture["coverage"]["records"][0]["source_hashes"].pop("scripts/validate_scope_readiness.py")
        self.assertFalse(validator.assess(**fixture, regressions_passed=True)["training_ready"])
        for current in ({}, {p: h for p, h in HASHES.items() if p.startswith("src/")},
                        {p: h for p, h in HASHES.items() if p != "src/boulder_v1/rl_env.py"},
                        {p: h for p, h in HASHES.items() if p != "src/boulder_v1/pretraining.py"}):
            fixture = gate_fixture()
            fixture["current_hashes"] = current
            self.assertFalse(validator.assess(**fixture, regressions_passed=True)["training_ready"])

    def test_preservation_requires_all_current_modules_producer_and_audit_dependencies(self):
        changes = [
            lambda p: p.pop("modules"),
            lambda p: p["modules"].pop("boulder_v1.pretraining"),
            lambda p: p["modules"]["boulder_v1.rl_env"].update(sha256="schema1"),
            lambda p: p.pop("validator_sha256"),
            lambda p: (p.pop("validator_sha256"), p["audit_dependencies"].update({
                "validate_ascent.py": HASHES["scripts/validate_ascent.py"]})),
            lambda p: p.update(validator_sha256="old-validator"),
            lambda p: p.pop("audit_dependencies"),
        ]
        for name in validator.PRODUCERS["preservation"][1:]:
            changes.extend((lambda p, n=name: p["audit_dependencies"].pop(n),
                            lambda p, n=name: p["audit_dependencies"].update({n: "old-helper"})))
        for mutate in changes:
            fixture = gate_fixture()
            mutate(fixture["preservation"]["provenance"])
            with self.subTest(mutation=mutate):
                result = validator.assess(**fixture, regressions_passed=True)
                self.assertFalse(result["training_ready"])
                self.assertFalse(result["gates"]["Stage53Preservation"])
                self.assertFalse(result["preservation_readout"]["provenance_current"])
        for name in validator.PRODUCERS["preservation"]:
            fixture = gate_fixture()
            fixture["current_hashes"].pop("scripts/" + name)
            self.assertFalse(validator.assess(**fixture, regressions_passed=True)["gates"]["Stage53Preservation"])

    def test_historical_modes_exempt_only_rl_env_and_absent_not_stale_pretraining(self):
        fixture = gate_fixture()
        self.assertTrue(validator.assess(**fixture, regressions_passed=True)["gates"]["ModeEquivalenceNativeSHA"])
        for mutate in (
            lambda f: f["modes"]["source_hashes"].update({"src/boulder_v1/pretraining.py": "old-contract"}),
            lambda f: f["modes"]["source_hashes"].pop("src/boulder_v1/rl_env.py"),
            lambda f: f["coverage"]["records"][0].update(evidence_valid=False),
            lambda f: f["coverage"].update(source_hashes_stable_during_run=False),
            lambda f: f["coverage"]["records"][0].update(native_trajectory_sha256=""),
        ):
            fixture = gate_fixture()
            mutate(fixture)
            self.assertFalse(validator.assess(**fixture, regressions_passed=True)["gates"]["ModeEquivalenceNativeSHA"])

    def test_schema_only_historical_mode_context_needs_fresh_exact_native_sha(self):
        fixture = gate_fixture()
        fixture["coverage"]["records"][0]["native_trajectory_sha256"] = "changed-native"
        result = validator.assess(**fixture, regressions_passed=True)
        self.assertFalse(result["gates"]["ModeEquivalenceNativeSHA"])


class ObservationProvenanceTests(unittest.TestCase):
    def test_hashes_include_all_current_sources_and_observation_producer(self):
        hashes = observation_audit.source_hashes()
        current = validator.source_hashes()
        expected = {p: h for p, h in current.items() if p.startswith("src/")
                    or p == "scripts/audit_observation_reference.py"}
        self.assertEqual(hashes, expected)

    def test_audit_records_start_hashes_and_end_stability_with_no_native_work(self):
        # This double tests report plumbing only, never native success evidence.
        for stable in (False, True):
            observation = {"observation_valid": np.ones(1, dtype=np.int8)}
            env = Mock(model=SimpleNamespace(nq=32, nv=31, nu=25), wait_action=0, reference=object())
            env.reset.return_value = observation, {}
            env.action_index.side_effect = lambda limb, target: (limb, target)
            env.observation_space.contains.return_value = True
            decision = 0

            def step(action):
                nonlocal decision
                if action != env.wait_action:
                    env.last_transfer = observation_audit.rl_env.execute_transfer(
                        env.model, None, None, None, env.reference, None, None)
                    env.reference = env.last_transfer["final_reference"]
                final = decision == 4
                decision += 1
                return observation, 0., final, False, {
                    "status": "SUCCESS", "observation_schema_version": 2, "observation_valid": True,
                    "goal_reached": final, "termination_reason": "GOAL" if final else None,
                    "native_time_s": float(decision), "action_duration_s": 1.}

            env.step.side_effect = step
            ending = HASHES if stable else HASHES | {"src/boulder_v1/rl_env.py": "changed"}
            with patch.object(observation_audit, "source_hashes", side_effect=(HASHES, ending)) as hashes, \
                    patch.object(observation_audit, "BoulderEnv", return_value=env), \
                    patch.object(observation_audit, "audit_reference_alias", return_value={}), \
                    patch.object(observation_audit.rl_env, "execute_transfer", side_effect=lambda *a: {
                        "final_reference": object()}), \
                    patch("mujoco.mj_step", side_effect=AssertionError("No native integration allowed")):
                report = observation_audit.run_audit()
            self.assertEqual(hashes.call_count, 2)
            self.assertEqual(report["source_hashes"], HASHES)
            self.assertEqual(report["source_hashes_stable_during_run"], stable)


class CLITests(unittest.TestCase):
    def test_native_entrypoint_imports_before_stock_factory_without_integrating(self):
        with patch.object(validator, "make_scoped_env", side_effect=RuntimeError("factory boundary")) as factory:
            with self.assertRaisesRegex(RuntimeError, "factory boundary"):
                validator.native_episode(validator.STRONG, "symmetric", "A")
        factory.assert_called_once_with(validator.STRONG, "symmetric", max_actions=12,
                                        max_time_s=120., record_samples=False)

    def test_archives_existing_directories_and_missing_coverage_rejected_before_native(self):
        for args in (["--output", str(validator.ROOT / "outputs/stage6b0-throughput")],
                     ["--output", str(validator.ROOT / "outputs/stage6b1-mixed")],
                     ["--output", "/tmp/opencode/stage6b1-readiness-outside"],
                     ["--suite", "readiness", "--output", str(validator.ROOT / "outputs/stage6b1-readiness-no-input")],
                     ["--suite", "coverage", "--coverage-report", "unused.json", "--output",
                      str(validator.ROOT / "outputs/stage6b1-readiness-wrong-phase")]):
            with patch.object(validator, "native_episode") as native, redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    validator.main(args)
                native.assert_not_called()

    def test_json_walks_mappingproxy_and_refuses_overwriting(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as temporary:
            path = Path(temporary) / "report.json"
            validator.write_json(path, MappingProxyType({"ppo": validator.PPO_CONTRACT,
                                                        "metadata": validator.scope_metadata()}))
            saved = json.loads(path.read_text())
            self.assertEqual(saved["ppo"], dict(validator.PPO_CONTRACT))
            self.assertEqual(len(saved["metadata"]["scopes"]["A"]["cases"]), 9)
            with self.assertRaises(FileExistsError):
                validator.write_json(path, {})

    def test_readiness_phase_starts_no_native_work_and_prefers_new_preservation(self):
        for fresh in (False, True):
            with tempfile.TemporaryDirectory(dir="/tmp/opencode") as temporary:
                root = Path(temporary)
                outputs = root / "outputs"
                outputs.mkdir()
                coverage_path = outputs / "coverage.json"
                validator.write_json(coverage_path, {"records": []})
                for name in (["stage6b0-ascent-preservation", "stage6b1-ascent-preservation"] if fresh
                             else ["stage6b0-ascent-preservation"]):
                    directory = outputs / name
                    directory.mkdir()
                    preservation = gate_fixture()["preservation"]
                    if name == "stage6b0-ascent-preservation":
                        preservation["provenance"]["modules"].pop("boulder_v1.pretraining")
                        preservation["provenance"]["modules"]["boulder_v1.rl_env"]["sha256"] = "schema1"
                    validator.write_json(directory / "report.json", preservation)
                destination = outputs / "stage6b1-readiness-unit"
                with patch.object(validator, "ROOT", root), patch.object(validator, "source_hashes", return_value=HASHES), \
                        patch.object(validator, "native_episode") as native, redirect_stdout(io.StringIO()):
                    self.assertEqual(validator.main(["--suite", "readiness", "--coverage-report", str(coverage_path),
                                                     "--output", str(destination)]), 1)
                native.assert_not_called()
                report = json.loads((destination / "report.json").read_text())
                expected = "stage6b1-ascent-preservation" if fresh else "stage6b0-ascent-preservation"
                self.assertIn(expected, report["inputs"]["preservation"]["path"])
                self.assertEqual(report["preservation_readout"]["historical_not_new_run"], not fresh)
                self.assertFalse(report["training_ready"] or report["training_authorized"])

    def test_preservation_provenance_not_path_determines_freshness(self):
        for historical in (False, True):
            with self.subTest(historical=historical), tempfile.TemporaryDirectory(dir="/tmp/opencode") as temporary:
                root = Path(temporary)
                outputs = root / "outputs"
                outputs.mkdir()
                fixture = gate_fixture()
                coverage = fixture["coverage"]
                for index, record in enumerate(coverage["records"]):
                    path = outputs / f"episode-{index}.json"
                    validator.write_json(path, record)
                    record.update(evidence_json=str(path.relative_to(root)),
                                  evidence_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                coverage_path = outputs / "coverage.json"
                validator.write_json(coverage_path, coverage)
                args = ["--suite", "readiness", "--coverage-report", str(coverage_path), "--regressions-passed",
                        "--output", str(outputs / "stage6b1-readiness-provenance")]
                for kind, flag in (("mixed", "--mixed-report"), ("observation", "--observation-report"),
                                   ("modes", "--mode-equivalence-report"), ("preservation", "--preservation-report")):
                    if kind == "preservation":
                        if historical:
                            fixture[kind]["provenance"]["modules"].pop("boulder_v1.pretraining")
                            fixture[kind]["provenance"]["modules"]["boulder_v1.rl_env"]["sha256"] = "schema1"
                            path = outputs / "arbitrary-archived-report.json"
                        else:
                            directory = outputs / "stage6b0-ascent-preservation"
                            directory.mkdir()
                            path = directory / "report.json"
                    else:
                        path = outputs / f"{kind}.json"
                    validator.write_json(path, fixture[kind])
                    args.extend((flag, str(path)))
                with patch.object(validator, "ROOT", root), patch.object(validator, "source_hashes", return_value=HASHES), \
                        patch.object(validator, "native_episode") as native, redirect_stdout(io.StringIO()):
                    self.assertEqual(validator.main(args), int(historical))
                native.assert_not_called()
                report = json.loads((outputs / "stage6b1-readiness-provenance/report.json").read_text())
                self.assertEqual(report["training_ready"], not historical)
                self.assertEqual(report["preservation_readout"]["historical_not_new_run"], historical)
                self.assertFalse(report["scopes"]["B"]["training_ready"] or report["training_authorized"])

    def test_observation_cli_rejects_unstable_audit_without_running_native(self):
        for stable in (False, True):
            with tempfile.TemporaryDirectory(dir="/tmp/opencode") as temporary:
                report = {"goal_reached": True, "reference_alias": {"largest_torque_delta_Nm": 4.8},
                          "wall_time_s": 0., "source_hashes": HASHES,
                          "source_hashes_stable_during_run": stable}
                with patch.object(observation_audit, "run_audit", return_value=report) as run, \
                        redirect_stdout(io.StringIO()):
                    self.assertEqual(observation_audit.main(["--output", str(Path(temporary) / "audit.json")]),
                                     0 if stable else 1)
                run.assert_called_once_with("audited")

    def test_observation_cli_preserves_existing_evidence_before_native_work(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as temporary:
            path = Path(temporary) / "audit.json"
            validator.write_json(path, {"original": True})
            with patch.object(observation_audit, "run_audit") as run, redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    observation_audit.main(["--output", str(path)])
            run.assert_not_called()
            self.assertEqual(json.loads(path.read_text()), {"original": True})


if __name__ == "__main__":
    unittest.main()
