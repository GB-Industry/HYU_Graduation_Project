"""Real reference mathematics only; install guards/fences BEFORE test imports.

The full-kernel tests deliberately cover the complete declared curve, not a
100 ms proxy. Run those after production sources have stopped changing.
"""
from dataclasses import replace
from contextlib import ExitStack
from copy import deepcopy
import json
import inspect
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import mujoco

_entries = getattr(mujoco, "_nonphysical_entries", {})
if "mj_step" not in _entries or mujoco.mj_step is not _entries["mj_step"][0]:
    raise RuntimeError("Install scripts.run_reliability_tests.install_guards before application/test imports")
GUARDS = _entries["mj_step"][1]

import numpy as np

from boulder_v1 import foot_planning as p
from boulder_v1.contact_geometry import canonical_geometry
from boulder_v1.contact_reference import (ContactContinuationSpec, foot_reference_frames,
    plan_contact_alignment, plan_contact_capture)
from boulder_v1.geometry_preflight import assess_interval_clearance, contact_pairs
from boulder_v1.grasp import InitialContactError
from boulder_v1.schema import Limb
from boulder_v1.static_state import _foot_residual
from scripts import preflight_contact_pipeline as pipeline
from scripts.functional_climbing_support import ResourceBudget, build_exact_fixture, value_sha


def bench(side="RF", dt=.001):
    config = pipeline.ROOT / "configs/functional_climbing_continuation_v3.json"
    if not config.exists():
        config = pipeline.ROOT / "configs/functional_climbing_engineering_v2.json"
    jobs = json.loads(config.read_text())["jobs"]
    job = next(j for j in jobs if j["fixture"] == "bench_" + side.lower() and j["timestep"] == dt)
    return json.loads(json.dumps(job))


class PipelineContractTests(unittest.TestCase):
    def setUp(self):
        self.assertFalse(GUARDS.violations)

    def tearDown(self):
        self.assertFalse(GUARDS.violations)

    def test_plan_has_eight_roles_but_defaults_to_one_ms_benches(self):
        config = pipeline.DEFAULT_CONFIG
        if not config.exists():
            self.skipTest("v3 config is supplied by the main session")
        request = pipeline.plan(config)
        self.assertEqual([job["id"] for job in request["jobs"]], list(pipeline.DEFAULT_JOBS))
        self.assertEqual(len(request["configured_roles"]), 8)
        self.assertEqual(request["limits"]["workers"], 1)
        self.assertEqual(request["limits"]["wall_s"], 3600.)
        self.assertEqual(request["native_steps"], 0)
        with self.assertRaises(ValueError):
            pipeline.plan(config, [pipeline.DEFAULT_JOBS[0]] * 2)

    def test_bad_capture_selection_and_unsupported_roles_fail_closed(self):
        job = bench()
        for fractions in ((), (0., 0.), (-.1,), (float("nan"),), (True,)):
            row = pipeline.assess_contact_pipeline(job, capture_fractions=fractions)
            self.assertFalse(row["native_review_readiness"])
            self.assertFalse(row["reference_pipeline_feasible"])
            self.assertEqual(row["failure"]["phase"], "INPUT")
        job["fixture"] = "short"
        row = pipeline.assess_contact_pipeline(job)
        self.assertFalse(row["complete"])
        self.assertFalse(row["native_dispatch_ready"])

    def test_original_rf_source_interval_one_ms_passes_two_ms_stays_blocked(self):
        bundle = build_exact_fixture(bench())
        pairs = contact_pairs(bundle.model, bundle.scene.start_configuration)
        one = assess_interval_clearance(bundle.model, bundle.seed, .001, pairs)
        two = assess_interval_clearance(bundle.model, bundle.seed, .002, pairs)
        self.assertEqual(len(one.pair_inventory), 379)
        self.assertEqual(len(two.pair_inventory), 379)
        self.assertTrue(one.feasible, one.reason)
        self.assertGreater(one.minimum_interval_clearance_m, .001)
        self.assertAlmostEqual(one.minimum_interval_clearance_m, .002377, delta=1e-6)
        self.assertFalse(two.feasible)
        self.assertAlmostEqual(two.minimum_interval_clearance_m, -.000251, delta=1e-6)
        failing = [row for row in two.pair_inventory if not row.intended and row.classification != "CONDITIONALLY_CLEAR"]
        self.assertEqual(len(failing), 2)
        self.assertFalse(one.physical_continuous_certified)

    def test_two_ms_pipeline_keeps_alignment_feasible_but_never_launches(self):
        job = bench(dt=.002)
        job["reference_continuation"] = dict(alignment_s=.008, capture_s=.008)
        row = pipeline.assess_contact_pipeline(job)
        self.assertTrue(row["complete"], row.get("failure"))
        self.assertTrue(row["alignment_reference_feasible"])
        self.assertEqual(row["classification"], "BLOCKED_SOURCE_INTERVAL")
        self.assertFalse(row["native_review_readiness"])
        self.assertNotIn("flight", row)
        self.assertFalse(row["phases"])
        self.assertEqual(row["performance"]["reference_commands"], 0)
        self.assertIsNone(row["performance"]["wall_us_per_reference_command"])
        self.assertEqual(row["alignment"]["wall_s"], row["planning_wall_s"]["alignment"])
        self.assertGreaterEqual(row["performance"]["planning_wall_s"], 0.)

    def test_phase_telemetry_finalizes_real_commands_on_budget_failure(self):
        class StopBudget:
            stage = ""

            def check(self):
                if self.stage.endswith("/SOURCE_STABILIZE[3]"):
                    raise RuntimeError("Focused reference-command cutoff")

        job = bench()
        job["reference_continuation"] = dict(alignment_s=.008, capture_s=.008)
        row = pipeline.assess_contact_pipeline(job, budget=StopBudget())
        self.assertEqual(row["failure"]["phase"], "SOURCE_STABILIZE")
        self.assertFalse(row["complete"] or row["native_dispatch_ready"])
        self.assertEqual(row["readiness_scope"], pipeline.READINESS_SCOPE)
        self.assertEqual(row["performance"]["reference_commands"], 11)
        self.assertEqual(row["performance"]["reference_command_attempts"], 11)
        self.assertEqual(row["phases"]["SOURCE_ALIGNMENT"]["reference_commands"], 8)
        self.assertEqual(row["phases"]["SOURCE_STABILIZE"]["reference_commands"], 3)
        for phase in row["phases"].values():
            self.assertEqual(phase["reference_commands"], phase["intervals"])
            self.assertGreater(phase["wall_s"], 0.)
            self.assertAlmostEqual(phase["wall_us_per_reference_command"],
                1e6 * phase["wall_s"] / phase["reference_commands"])
        phase_wall = sum(phase["wall_s"] for phase in row["phases"].values())
        self.assertEqual(row["performance"]["reference_phase_wall_s"], phase_wall)
        self.assertEqual(row["performance"]["planning_wall_s"], row["planning_wall_s"]["alignment"])
        self.assertGreaterEqual(row["performance"]["wall_s"], phase_wall + row["performance"]["planning_wall_s"])

    def test_rejected_plan_preserves_failure_and_its_own_knot_index(self):
        job = bench()
        job["reference_continuation"] = dict(alignment_s=.004, capture_s=1.)
        bundle = build_exact_fixture(job)
        rate = np.zeros(bundle.model.nv)
        rate[int(bundle.model.joint("right_shoulder_pitch").dofadr[0])] = .01
        row = pipeline.assess_contact_pipeline(job, source_boundary=dict(
            qpos=bundle.seed, q_ref=bundle.seed, qd_ref=rate))
        self.assertFalse(row["complete"] or row["physical_success"])
        failure = row["alignment"]["failure"]
        self.assertEqual(failure["stage"], "reference")
        self.assertEqual(failure["index"], 1)
        self.assertEqual(row["failure"]["index"], failure["index"])
        self.assertEqual(row["failure"]["details"], dict(plan="alignment", plan_failure=failure))

    def test_selected_capture_stop_then_hold_keeps_original_two_second_load(self):
        from tests.test_contact_reference import archived_capture_boundary

        try:
            bundle, arguments, boundary = archived_capture_boundary("RF")
        except FileNotFoundError:
            self.skipTest("Read-only isolated capture-boundary receipt is not installed")
        model, dt = bundle.model, arguments["dt"]
        capture = plan_contact_capture(model, **arguments)
        self.assertTrue(capture.feasible, (capture.reason, capture.failure))
        selection = capture.metadata["capture_horizon_selection"]
        self.assertGreater(selection["chosen_duration_s"], 0.)
        self.assertLess(selection["chosen_duration_s"], arguments["spec"].capture_s)
        self.assertEqual([attempt["feasible"] for attempt in selection["attempts"]],
            [False] * (len(selection["attempts"]) - 1) + [True])
        self.assertIn("index", selection["attempts"][0]["failure"])
        self.assertIn("initial anchored position", selection["attempts"][0]["reason"])
        self.assertGreater(np.max(np.abs(arguments["qd_ref"])), 0.)
        np.testing.assert_array_equal(capture.qpos[0], boundary["incoming_q_ref"])
        np.testing.assert_array_equal(capture.qd_ref[0], boundary["incoming_qd_ref"])
        np.testing.assert_array_equal(capture.metadata["initial_qdd_ref"], boundary["incoming_qdd_ref"])
        commands = list(pipeline._load_reference_commands(capture, 2., dt))
        stop = len(capture.qpos) - 1
        self.assertEqual(len(commands), 2000)
        self.assertEqual(stop * dt, selection["chosen_duration_s"])
        self.assertEqual([index for _, index in commands[:stop]], list(range(1, stop + 1)))
        self.assertTrue(all(index is None and pose == capture.qpos[-1] for pose, index in commands[stop:]))
        with self.assertRaises(ValueError):
            pipeline._load_reference_commands(capture, (stop - 1) * dt, dt)

        state = p.initialize_coordinated_foot_reference(model, bundle.seed, arguments["q_ref"], arguments["qd_ref"])
        state = replace(state, qdd_ref=tuple(arguments["incoming_qdd_ref"]))
        self.assertEqual(state.foot_anchors, arguments["foot_anchors"])
        measured = arguments["measured_qpos"].copy()
        # Exercise the real stop-to-hold join, not an expensive flight-prefix replay.
        for pose, index in commands[:stop + 2]:
            if index is None:
                pose = np.asarray(state.q_ref).copy()
                pose[:7] = state.generation_root_qpos
            options = dict(continuation_plan=capture, continuation_index=index, continuation_phase="LOAD") if index else dict(
                foot_tasks=foot_reference_frames(model, pose))
            sample = p.sample_coordinated_foot_reference(model, measured, state.q_ref, state.qd_ref,
                arguments["limb"], arguments["target_frame"], pose, dt=dt, spec=arguments["path_spec"],
                state=state, allowed_pairs=arguments["allowed_pairs"], landing=True,
                interval_clearance=True, geometry_details=False, reference_time_s=state.accepted_index * dt, **options)
            self.assertTrue(sample.feasible, (index, sample.failure))
            state = sample.governor_state
            measured = np.asarray(state.q_ref).copy()
            if index == stop:
                stopped_reference = state.q_ref
        self.assertEqual(state.accepted_index, stop + 2)
        self.assertEqual(state.q_ref, stopped_reference)
        np.testing.assert_allclose(state.q_ref, capture.qpos[-1], rtol=0, atol=1e-10)
        np.testing.assert_array_equal(state.qd_ref, np.zeros(model.nv))
        self.assertEqual(state.foot_anchors, arguments["foot_anchors"])

    def test_production_departure_contract_is_explicit_and_plan_bound(self):
        self.assertIn("source_departure", inspect.signature(p.sample_coordinated_foot_reference).parameters)
        self.assertIn("geometry_details", inspect.signature(p.sample_coordinated_foot_reference).parameters)
        self.assertIn("reference_continuation", inspect.signature(p.plan_foot_path).parameters)
        self.assertTrue(callable(p.initialize_source_departure))
        self.assertTrue(callable(p.assess_source_departure_geometry))
        self.assertTrue(callable(p.check_source_departure_endpoint))

    def test_compact_geometry_keeps_real_verdict_motor_history_and_all_pair_checks(self):
        bundle = build_exact_fixture(bench())
        model, seed, limb = bundle.model, bundle.seed, Limb.RIGHT_FOOT
        state = p.initialize_coordinated_foot_reference(model, seed, seed, np.zeros(model.nv))
        options = dict(dt=.001, spec=p.FootPathSpec(**bench()["foot_path"]), state=state,
                       allowed_pairs=contact_pairs(model, bundle.scene.start_configuration), interval_clearance=True)
        detailed = p.sample_coordinated_foot_reference(model, seed, state.q_ref, state.qd_ref,
            limb, state.foot_anchors[limb], seed, **options)
        compact = p.sample_coordinated_foot_reference(model, seed, state.q_ref, state.qd_ref,
            limb, state.foot_anchors[limb], seed, geometry_details=False, **options)
        self.assertTrue(detailed.feasible, detailed.reason)
        self.assertTrue(compact.feasible, compact.reason)
        self.assertEqual(compact.q_ref, detailed.q_ref)
        self.assertEqual(compact.qd_ref, detailed.qd_ref)
        self.assertEqual(compact.governor_state, detailed.governor_state)
        compact_bounds = dict(compact.metadata["geometry"]["bounds"])
        self.assertIs(compact_bounds.pop("retain_contributions"), False)
        self.assertEqual(compact_bounds, detailed.metadata["geometry"]["bounds"])
        self.assertFalse(compact.metadata["geometry"]["contributions_retained"])
        for key in ("feasible", "classification", "minimum_interval_clearance_m", "worst_pair",
                    "conditional_interval_separation", "physical_continuous_certified"):
            self.assertEqual(compact.metadata["geometry"][key], detailed.metadata["geometry"][key])
        self.assertEqual(compact.metadata["actual_geometry"]["pair_counts"]["eligible"], 379)
        self.assertEqual(compact.metadata["geometry"]["eligible_pairs"], 379)
        self.assertEqual(compact.metadata["geometry"]["checked_pairs"], 379)
        self.assertEqual(sum(compact.metadata["geometry"]["classification_counts"].values()), 379)
        self.assertNotIn("pair_inventory", compact.metadata["geometry"])
        self.assertEqual(len(detailed.metadata["geometry"]["pair_inventory"]), 379)

    def test_first_positive_release_tolerates_numeric_zero_at_next_real_bridge_knot(self):
        bundle = build_exact_fixture(bench())
        model, seed, limb, dt = bundle.model, bundle.seed, Limb.RIGHT_FOOT, .001
        begin = foot_reference_frames(model, seed)[limb]
        target = replace(begin, position=tuple(np.asarray(begin.position) + .01 * np.asarray(begin.normal)))
        path = p.FootPathSpec(tracking_mode="coordinated", bridge_s=2., lift_s=.1,
                              separation_s=.02, reach_s=.008, clearance_m=0., outward_m=0.)
        supports = contact_pairs(model, {l: h for l, h in bundle.scene.start_configuration.items() if l != limb})
        source_pair = contact_pairs(model, {limb: "right_foot"})[0]
        # The short tail does not alter the real two-second source joint bridge.
        plan = p.plan_foot_path(model, seed, limb, begin, target, path, dt=dt,
            allowed_pairs=supports, source_pair=source_pair, reference_continuation=ContactContinuationSpec())
        self.assertTrue(plan.feasible, plan.reason)
        state = p.initialize_coordinated_foot_reference(model, seed, seed, np.zeros(model.nv))
        scratch = mujoco.MjData(model)
        scratch.eq_active[:] = False
        for knot, pose in enumerate(plan.bridge_qpos):
            scratch.qpos[:] = state.q_ref
            mujoco.mj_kinematics(model, scratch)
            gap = mujoco.mj_geomDistance(model, scratch, *(model.geom(name).id for name in source_pair), 2., None)
            if gap > 0.:
                departure = p.initialize_source_departure(model, state.q_ref, state.q_ref, limb, plan,
                    bridge_start_time_s=0., release_time_s=knot * dt, reference_index=knot)
                allowed = supports
            else:
                departure, allowed = None, (*supports, source_pair)
            sample = p.sample_coordinated_foot_reference(model, state.q_ref, state.q_ref, state.qd_ref,
                limb, plan.bridge_frames[knot], pose, dt=dt, spec=path, state=state, allowed_pairs=allowed,
                foot_tasks=foot_reference_frames(model, pose), interval_clearance=True,
                reference_time_s=knot * dt, source_departure=departure)
            self.assertTrue(sample.feasible, (knot, sample.failure, sample.metadata.get("source_departure")))
            if departure is not None:
                self.assertIsInstance(sample.governor_state.source_departure, p.SourceDepartureState)
                self.assertEqual(sample.governor_state.source_departure.reference_index, knot + 1)
                self.assertEqual(sample.governor_state.source_departure.deadline_time_s, 2.)
                break
            state = sample.governor_state
        else:
            self.fail("Real source bridge did not produce an analytical positive-gap release")

    def test_archived_boundaries_use_exact_one_ms_model_and_real_alignment(self):
        for side in ("LF", "RF"):
            with self.subTest(side=side):
                job = bench(side)
                try:
                    boundary = pipeline.archived_source_boundary(job)
                except FileNotFoundError:
                    self.skipTest("Read-only closed archive is not installed")
                bundle = build_exact_fixture(job)
                model = bundle.model
                self.assertEqual(float(model.opt.timestep), .001)
                state = p.initialize_coordinated_foot_reference(model, boundary["qpos"], boundary["q_ref"], boundary["qd_ref"])
                pairs = contact_pairs(model, bundle.scene.start_configuration)
                spec = ContactContinuationSpec(alignment_s=.2, capture_s=.2)
                path = p.FootPathSpec(**job["foot_path"])
                plan = plan_contact_alignment(model, boundary["qpos"], state.q_ref, state.qd_ref,
                    dt=.001, spec=spec, path_spec=path, foot_anchors=state.foot_anchors, allowed_pairs=pairs)
                self.assertTrue(plan.feasible, (plan.reason, plan.failure))
                np.testing.assert_array_equal(plan.qpos[0], boundary["q_ref"])
                np.testing.assert_array_equal(plan.qd_ref[0], boundary["qd_ref"])
                np.testing.assert_array_equal(plan.qd_ref[-1], np.zeros(model.nv))
                self.assertGreater(plan.residuals[0][Limb.RIGHT_FOOT]["position_m"], .00025)
                limb = Limb(job["moves"][0][0])
                sample = p.sample_coordinated_foot_reference(model, boundary["qpos"], state.q_ref, state.qd_ref,
                    limb, state.foot_anchors[limb], plan.qpos[1], dt=.001, spec=path, state=state,
                    allowed_pairs=pairs, continuation_plan=plan, continuation_index=1,
                    continuation_phase="SOURCE_ALIGNMENT", interval_clearance=True)
                self.assertTrue(sample.feasible, (sample.reason, sample.failure))
                self.assertEqual(sample.governor_state.foot_anchors, state.foot_anchors)
                self.assertIn("NOT native 1 ms replay", boundary["provenance"]["interpretation"])

    def test_real_capture_brakes_nonzero_incoming_rates_and_preserves_acceleration(self):
        bundle = build_exact_fixture(bench())
        model, seed = bundle.model, bundle.seed
        anchors = foot_reference_frames(model, seed)
        rate, acceleration = np.zeros(model.nv), np.zeros(model.nv)
        incoming = seed.copy()
        joint = model.joint("right_hip_roll")
        incoming[int(joint.qposadr[0])] += .0002
        rate[int(joint.dofadr[0])] = -.0005
        acceleration[int(joint.dofadr[0])] = -.0001
        before = incoming.tobytes(), rate.tobytes(), acceleration.tobytes()
        spec = ContactContinuationSpec(alignment_s=.2, capture_s=.2)
        plan = plan_contact_capture(model, seed, incoming, rate, Limb.RIGHT_FOOT, anchors[Limb.RIGHT_FOOT],
            dt=.001, spec=spec, foot_anchors=anchors, allowed_pairs=contact_pairs(model, bundle.scene.start_configuration),
            incoming_qdd_ref=acceleration)
        self.assertTrue(plan.feasible, (plan.reason, plan.failure))
        np.testing.assert_array_equal(plan.qpos[0], incoming)
        np.testing.assert_array_equal(plan.qd_ref[0], rate)
        np.testing.assert_array_equal(plan.metadata["initial_qdd_ref"], acceleration)
        np.testing.assert_array_equal(plan.qd_ref[-1], np.zeros(model.nv))
        self.assertEqual(before, (incoming.tobytes(), rate.tobytes(), acceleration.tobytes()))
        target = canonical_geometry(bundle.scene.region("right_foot_target")).foot_frame
        rejected = plan_contact_capture(model, seed, incoming, rate, Limb.RIGHT_FOOT, target,
            dt=.001, spec=spec, foot_anchors=anchors, allowed_pairs=contact_pairs(model, bundle.scene.start_configuration))
        self.assertFalse(rejected.feasible)
        self.assertEqual(rejected.failure["stage"], "capture_entry")

    def test_one_mm_site_gate_does_not_replace_real_support_face_touch(self):
        from boulder_v1.contact_ik import solve_foot_reference

        bundle = build_exact_fixture(bench())
        model, seed, limb = bundle.model, bundle.seed, Limb.RIGHT_FOOT
        geometry = canonical_geometry(bundle.scene.region("right_foot_target"))
        target = geometry.foot_frame
        scratch = mujoco.MjData(model)
        scratch.eq_active[:] = False
        for offset in (.0005, 0.):
            frame = replace(target, position=tuple(np.asarray(target.position) + offset * np.asarray(target.normal)))
            solved = solve_foot_reference(model, seed, limb, frame, tolerance=1e-10)
            self.assertTrue(solved.converged, solved.reason)
            scratch.qpos[:] = solved.qpos
            mujoco.mj_kinematics(model, scratch)
            self.assertLess(np.linalg.norm(scratch.site("right_foot_site").xpos - target.position), .001)
            if offset:
                with self.assertRaises(InitialContactError):
                    _foot_residual(model, scratch, limb, bundle.scene.region("right_foot_target"), geometry)
                metrics = pipeline._check_hypothetical_load_support(bundle, solved.qpos,
                    {**bundle.scene.start_configuration, limb: "right_foot_target"}, limb)
                self.assertLess(metrics["root_balance_residual"], 1e-8)
                self.assertLess(metrics["motor_utilization_max"], 1.)
                self.assertFalse(metrics["native_contact_verified"] or metrics["applied_force_verified"])
            else:
                residual = _foot_residual(model, scratch, limb, bundle.scene.region("right_foot_target"), geometry)
                self.assertGreater(residual.overlap_area, 0.)
        frame = replace(target, position=tuple(np.asarray(target.position) + .0011 * np.asarray(target.normal)))
        solved = solve_foot_reference(model, seed, limb, frame, tolerance=1e-10)
        self.assertTrue(solved.converged, solved.reason)
        with self.assertRaises(ValueError):
            pipeline._check_hypothetical_load_support(bundle, solved.qpos,
                {**bundle.scene.start_configuration, limb: "right_foot_target"}, limb)


class ContactPipelineCliTests(unittest.TestCase):
    """TEST_ONLY wrapper/IO plumbing; temporary receipts are not readiness proof."""

    def cli(self, *, complete=True, ready=True, dt=.001, source_changed=False, helper_exceeded=None):
        from scripts import functional_climbing_support as support
        from scripts import preflight_functional_architecture as architecture
        from scripts import run_reliability_tests as runner

        job = dict(id="RF-bench-1ms" if dt == .001 else "RF-bench-2ms", fixture="bench_rf", timestep=dt)
        request = dict(config=str(pipeline.DEFAULT_CONFIG), config_sha256="c" * 64,
                       jobs=[job], capture_fractions=[0., .5, 1.])
        receipt = dict(complete=complete, native_dispatch_ready=ready, native_review_readiness=ready,
            job=job, job_sha256=value_sha(job), model_xml_sha256="m" * 64, sources_unchanged=True,
            source_interval_binding=dict(dt_s=dt, job_sha256=value_sha(job)),
            startup_assessment=dict(admissible=ready),
            reference_pipeline=dict(complete=True, reference_pipeline_feasible=dt == .001,
                native_review_readiness=dt == .001,
                classification="REFERENCE_PIPELINE_CLEAR" if dt == .001 else "BLOCKED_SOURCE_INTERVAL"),
            archived_alignment=dict(feasible=True, initial_history_exact=True, endpoint_stop_checked=True),
            resources=dict(max_wall_s=1800., budget_exceeded=helper_exceeded),
            gaps=[] if ready else [helper_exceeded or "TEST_ONLY wrapper gate rejected"],
            native_steps=0, native_episodes=0, physical_success=False, scope="TEST_ONLY CLI plumbing")
        before = {"configs/functional_climbing_continuation_v3.json": request["config_sha256"],
                  "scripts/preflight_contact_pipeline.py": "s" * 64}
        after = before | ({"scripts/preflight_contact_pipeline.py": "x" * 64} if source_changed else {})
        real_sha = support.file_sha

        def file_sha(path):
            return request["config_sha256"] if Path(path) == pipeline.DEFAULT_CONFIG else real_sha(path)

        with TemporaryDirectory(prefix="test-contact-cli-", dir=pipeline.ROOT / "outputs") as temporary, ExitStack() as stack:
            output = Path(temporary) / "diagnostic"
            mocks = {}
            for owner, name, options in (
                (architecture, "checked_output", dict(side_effect=lambda path: Path(path))),
                (architecture, "inventory", dict(return_value={"scope": "TEST_ONLY closed-tree inventory"})),
                (runner, "install_guards", dict(return_value=GUARDS)),
                (runner, "install_io_fence", {}),
                (runner, "guard_child_processes", {}),
                (runner, "source_hashes", dict(side_effect=[before, after])),
                (pipeline.sys, "addaudithook", {}),
                (support, "file_sha", dict(side_effect=file_sha)),
                (support, "ResourceBudget", dict(wraps=support.ResourceBudget)),
                (support, "preflight_job", dict(return_value=deepcopy(receipt))),
                (pipeline, "assess_contact_pipeline", dict(side_effect=AssertionError("No duplicate full pipeline"))),
                (pipeline, "assess_archived_alignment", dict(side_effect=AssertionError("No duplicate archived alignment"))),
            ):
                mocks[name] = stack.enter_context(patch.object(owner, name, **options))
            status = pipeline.run(request, output)
            mocks["preflight_job"].assert_called_once()
            active = mocks["preflight_job"].call_args.kwargs["budget"]
            mocks["preflight_job"].assert_called_once_with(job, budget=active)
            mocks["ResourceBudget"].assert_called_once_with(wall_s=3600., rss_gib=2.)
            self.assertEqual(active.wall_s, 3600.)
            mocks["assess_contact_pipeline"].assert_not_called()
            mocks["assess_archived_alignment"].assert_not_called()
            summary = support.read_json(output / "summary.json")
            self.assertEqual(summary["jobs"], {job["id"]: receipt})
            for suffix, expected in (("preflight", receipt), ("pipeline", receipt["reference_pipeline"]),
                                     ("archived-alignment", receipt["archived_alignment"])):
                path = output / (job["id"] + "-" + suffix + ".json")
                payload = support.read_json(path)
                self.assertEqual({k: v for k, v in payload.items() if k != "payload_sha256"}, expected)
                self.assertEqual(summary["artifacts_sha256"][path.name], real_sha(path))
            self.assertEqual(summary["selected_jobs"], [job["id"]])
            self.assertIn("selected job IDs only", summary["native_budget_request_ready_scope"])
            self.assertEqual(summary["resources"]["max_wall_s"], 3600.)
            self.assertEqual(summary["jobs"][job["id"]]["resources"]["max_wall_s"], 1800.)
            self.assertFalse(GUARDS.violations)
            return status, summary

    def test_cli_calls_wrapper_once_and_saves_exact_receipt_and_hashed_extractions(self):
        status, summary = self.cli()
        self.assertEqual(status, 0)
        self.assertTrue(summary["complete"] and summary["native_budget_request_ready"])
        self.assertTrue(summary["native_dispatch_ready"] and summary["native_review_readiness"])
        self.assertEqual(summary["status"], "REFERENCE_REVIEW_READY")
        self.assertFalse(summary["physical_success"])

    def test_wrapper_gate_overrides_positive_raw_pipeline_but_diagnostic_is_complete(self):
        status, summary = self.cli(ready=False)
        self.assertEqual(status, 0)
        self.assertTrue(summary["complete"])
        self.assertFalse(summary["native_budget_request_ready"] or summary["native_dispatch_ready"])
        self.assertTrue(summary["jobs"]["RF-bench-1ms"]["reference_pipeline"]["native_review_readiness"])
        self.assertEqual(summary["status"], "DIAGNOSTICS_COMPLETE_BLOCKED")

    def test_declared_two_ms_negative_is_complete_blocked_and_exits_zero(self):
        status, summary = self.cli(ready=False, dt=.002)
        self.assertEqual(status, 0)
        self.assertTrue(summary["complete"])
        self.assertFalse(summary["native_budget_request_ready"])
        self.assertEqual(summary["jobs"]["RF-bench-2ms"]["reference_pipeline"]["classification"], "BLOCKED_SOURCE_INTERVAL")

    def test_incomplete_strict_helper_budget_receipt_never_promotes_readiness(self):
        status, summary = self.cli(complete=False, ready=False, helper_exceeded="WALL_CAP_EXCEEDED at 1800 s")
        self.assertEqual(status, 1)
        self.assertFalse(summary["complete"] or summary["native_budget_request_ready"])
        self.assertEqual(summary["status"], "FAILED_CLOSED")
        self.assertIn("1800", summary["jobs"]["RF-bench-1ms"]["resources"]["budget_exceeded"])

    def test_preservation_change_blocks_even_a_positive_wrapper(self):
        status, summary = self.cli(source_changed=True)
        self.assertEqual(status, 1)
        self.assertFalse(summary["complete"] or summary["native_budget_request_ready"])
        self.assertFalse(summary["sources_unchanged"])
        self.assertTrue(summary["old_campaign_unchanged"])
        self.assertTrue(summary["errors"])


class FullPipelineTests(unittest.TestCase):
    """Expensive, real full-curve tests; no mocked planner/geometry/support results."""

    def check_pipeline(self, side):
        job = bench(side)
        before = value_sha(job)
        with ResourceBudget(wall_s=3600., rss_gib=2.) as budget:
            row = pipeline.assess_contact_pipeline(job, budget=budget)
        self.assertIsNone(budget.exceeded)
        self.assertTrue(row["reference_pipeline_feasible"], row.get("failure"))
        self.assertTrue(row["native_review_readiness"], row.get("gaps"))
        self.assertFalse(row["geometry_details"] or row["native_contact_maintenance_verified"])
        self.assertEqual(row["readiness_scope"], pipeline.READINESS_SCOPE)
        self.assertEqual(value_sha(job), before)
        self.assertEqual(len(row["capture_windows"]), 3)
        self.assertTrue(row["unsafe_earlier_capture"]["rejected_at_site_gate"])
        self.assertGreater(row["capture_window_selection"]["prior_gap_m"], .001)
        self.assertGreater(row["capture_window_selection"]["earliest_admissible_knot"],
                           row["capture_window_selection"]["earliest_gate_knot"])
        self.assertFalse(row["site_gate_without_support_face"]["support_face_admissible"])
        departure = row["source_departure"]
        self.assertEqual(departure["classification"], "DEPARTURE_CORRIDOR_UNCERTIFIED")
        self.assertFalse(departure["intended"] or departure["native_release_verified"])
        self.assertTrue(departure["endpoint"]["feasible"])
        self.assertGreaterEqual(departure["endpoint"]["actual_gap_m"], .001)
        self.assertGreater(departure["below_margin_samples"], 0)
        self.assertEqual(row["phases"]["LIFT"]["corridor_intervals"], departure["samples_checked"])
        self.assertEqual(set(row["phases"]), {"SOURCE_ALIGNMENT", "SOURCE_STABILIZE", "UNLOAD", "LIFT", "THREE_POINT", "REACH", "LANDING"})
        for branch in row["capture_windows"]:
            self.assertLessEqual(branch["gap_m"], .001)
            self.assertTrue(np.any(np.asarray(branch["incoming_qd_ref"]) != 0.))
            np.testing.assert_array_equal(branch["final_qd_ref"], np.zeros(len(branch["final_qd_ref"])))
            self.assertEqual(branch["final_contacts"], job["goal_contacts"])
            self.assertEqual(branch["reference_clock_s"], branch["reference_intervals"] * job["timestep"])
            self.assertEqual(branch["reference_intervals"], branch["event"]["tick"]
                + sum(phase["reference_commands"] for phase in branch["phases"].values()))
            self.assertEqual(set(branch["phases"]), {"LOAD", "SETTLE", "FINAL_HOLD"})
            load = branch["phases"]["LOAD"]
            self.assertEqual(branch["load_s"], 2.)
            self.assertGreater(branch["capture_stop_s"], 0.)
            self.assertLessEqual(branch["capture_stop_s"], row["reference_continuation"]["capture_s"])
            self.assertEqual(load["reference_commands"], round(2. / job["timestep"]))
            self.assertEqual(load["capture_stop_intervals"], branch["capture"]["knots"] - 1)
            self.assertEqual(branch["capture_stop_s"], load["capture_stop_intervals"] * job["timestep"])
            self.assertEqual(load["post_stop_hold_intervals"], load["reference_commands"] - load["capture_stop_intervals"])
            self.assertTrue(load["capture_stop_exact"])
            self.assertEqual(load["capture_stop_tick"], branch["event"]["tick"] + load["capture_stop_intervals"])
            self.assertEqual(load["support_allocations"], 2 * load["support_poses"])
            self.assertGreaterEqual(load["conditional_target_patch_allocations"], 0)
            self.assertLessEqual(load["conditional_target_patch_allocations"], load["support_poses"])
            self.assertLessEqual(load["conditional_target_site_gap_max_m"], .001)
            for phase in (*row["phases"].values(), *branch["phases"].values()):
                self.assertEqual(phase["interval_checks"], phase["intervals"])
                self.assertEqual(phase["reference_commands"], phase["intervals"])
                self.assertEqual(phase["reference_command_attempts"], phase["intervals"])
                self.assertGreater(phase["wall_s"], 0.)
                self.assertEqual(phase["interval_pair_checks"], phase["intervals"] * phase["eligible_pairs"])
                self.assertGreater(phase["support_poses"], 0)
                self.assertLessEqual(phase["rate_max_rad_s"], .5 + 1e-10)
                self.assertLessEqual(phase["acceleration_max_rad_s2"], 2. + 1e-7)
        self.assertEqual(row["native_steps"], 0)
        logs = [row, *row["capture_windows"]]
        self.assertEqual(row["performance"]["reference_commands"],
            sum(phase["intervals"] for log in logs for phase in log["phases"].values()))
        self.assertEqual(row["performance"]["planning_wall_s"],
            sum(seconds for log in logs for seconds in log["planning_wall_s"].values()))
        for key in ("alignment", "flight", "reach_replan"):
            self.assertEqual(row[key]["wall_s"], row["planning_wall_s"][key])
        for branch in row["capture_windows"]:
            self.assertEqual(branch["capture"]["wall_s"], branch["planning_wall_s"]["capture"])
        self.assertFalse(row["physical_success"] or row["native_capture_verified"] or GUARDS.violations)

    def test_rf_frozen_root_canonical_target_earliest_nominal_and_late_capture(self):
        self.check_pipeline("RF")

    def test_lf_frozen_root_canonical_target_earliest_nominal_and_late_capture(self):
        self.check_pipeline("LF")


if __name__ == "__main__":
    unittest.main(verbosity=2)
