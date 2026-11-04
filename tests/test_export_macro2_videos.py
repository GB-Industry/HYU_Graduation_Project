"""Synthetic lifecycle, artifact evidence and fresh guarded dependency checks.

No export worker, GL, encoder, GPU query, native step, actor or training job runs.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from unittest.mock import MagicMock, patch

from scripts import export_macro2_videos as export


class ExportBudgetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.auth = self.root / "authorization.json"
        self.rules = json.loads(export.AUTH.read_text()) | {"unit_test_only": True}
        self.auth.write_text(json.dumps(self.rules))
        self.supervisor = export.Supervisor(self.root / "jobs", self.auth)

    def reserve(self, case="frozen_base", cap=8, **kwargs):
        return self.supervisor.reserve("check", dict(case=case, plan_sha256="a" * 64), export.ZERO,
            cap, frozen_sources={}, **kwargs)

    def set_job(self, job, **values):
        with self.supervisor.db() as db:
            self.supervisor._put(db, job | values)

    def execute(self, job, code):
        return self.supervisor.execute(job, [sys.executable, "-B", "-c", code])

    def test_cancel_spends_case_no_duplicate_or_orphan_directory(self):
        job = self.reserve()
        self.supervisor.cancel(job["id"])
        before = set(self.supervisor.directory.iterdir())
        with self.assertRaisesRegex(RuntimeError, "no retries"):
            self.reserve()
        self.assertEqual(before, set(self.supervisor.directory.iterdir()))
        self.assertEqual(self.supervisor.status()["attempts"], 1)

    def test_atomic_single_worker_admission(self):
        def reserve(case):
            try:
                return self.reserve(case)
            except RuntimeError:
                return None
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs = list(pool.map(reserve, export.CASES))
        self.assertEqual(sum(j is not None for j in jobs), 1)
        self.assertEqual(len(self.supervisor.status()["jobs"]), 1)

    def test_attempt_count_cap_even_when_no_runtime_spent(self):
        for case in export.CASES:
            self.supervisor.cancel(self.reserve(case)["id"])
        state = self.supervisor.status()
        self.assertEqual(state["attempts"], 3)
        self.assertEqual(state["completed_runtime_s"], 0)
        self.assertEqual(state["spent_counts"], export.ZERO)
        with self.assertRaises(RuntimeError):
            self.reserve()

    def test_cumulative_reservations_do_not_refund_and_maximum_is_conjunctive(self):
        for case in ("frozen_base", "motor_base"):
            self.supervisor.cancel(self.reserve(case, 240)["id"])
        with self.assertRaisesRegex(RuntimeError, "Aggregate"):
            self.reserve("longer_5pct", 121)
        self.supervisor.cancel(self.reserve("longer_5pct", 120)["id"])
        self.assertEqual(self.supervisor.status()["cumulative_reserved_runtime_s"], 600)

    def test_runtime_and_idle_time_invariance(self):
        with patch.object(export.base, "clock", return_value=100):
            job = self.reserve()
        self.set_job(job, state="running", started_clock=100.)
        with patch.object(export.base, "clock", return_value=102):
            final = self.supervisor.close(job["id"], "succeeded", verified_end=True)
        self.assertEqual(final["charged_runtime_s"], 2)
        with patch.object(export.base, "clock", return_value=1e12):
            status = self.supervisor.status()
            self.assertEqual(status["completed_runtime_s"], 2)
            self.assertEqual(status["running_runtime_s"], 0)

    def test_unknown_start_full_cap_blocks_all_cases(self):
        job = self.reserve()
        self.set_job(job, state="launching", launch_intent_clock=export.base.clock())
        final = self.supervisor.close(job["id"], "failed", verified_end=False)
        self.assertEqual(final["state"], "uncertain")
        self.assertGreaterEqual(final["charged_runtime_s"], 8)
        with self.assertRaisesRegex(RuntimeError, "unknown"):
            self.reserve("motor_base")

    def test_all_counters_strictly_zero_and_native_kinds_closed(self):
        for kind in ("native", "training", "teacher", "evaluation", "baseline", "render", "export"):
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                self.supervisor.reserve(kind, dict(case="frozen_base", plan_sha256="a" * 64), export.ZERO)
        for counter in export.ZERO:
            for value in (1, -1, False, 0.):
                with self.subTest(counter=counter, value=value), self.assertRaises(ValueError):
                    self.supervisor.reserve("check", dict(case="frozen_base", plan_sha256="a" * 64),
                        export.ZERO | {counter: value})
        for case in ("arbitrary", "fourth_montage", "../motor_base"):
            with self.assertRaises(ValueError):
                self.reserve(case)

    def test_invalid_caps_and_reservation_is_graphics_free(self):
        for cap in (0, 5, 241, True, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                self.reserve(cap=cap)
        with patch.object(self.supervisor, "graphics", side_effect=AssertionError("No GPU")), \
                patch.object(export.base, "graphics_vram", side_effect=AssertionError("No GPU")), \
                patch.dict(sys.modules, {"mujoco": None, "torch": None}):
            self.reserve()

    def test_account_binds_one_plan_sha_and_authorization(self):
        job = self.reserve()
        self.supervisor.cancel(job["id"])
        with self.assertRaisesRegex(ValueError, "immutable plan"):
            self.supervisor.reserve("check", dict(case="motor_base", plan_sha256="b" * 64), export.ZERO, 8)
        self.auth.write_text(json.dumps(self.rules | {"jobs": 2}))
        with self.assertRaisesRegex(ValueError, "cannot change"):
            self.supervisor.status()

    def test_authority_hard_caps_and_canonical_path(self):
        for key, value in dict(jobs=4, videos=4, aggregate_runtime_s=601, per_job_runtime_s=241,
                default_runtime_s=181, max_workers=2, max_encoder_children=2,
                aggregate_cpu_tree_rss_bytes=2 * 1024**3 + 1, gpu_vram_bytes=5 * 1024**3 + 1,
                gpu_capacity_reserve_bytes=1024**3 - 1, native_authorized=True, retries=1).items():
            self.auth.write_text(json.dumps(self.rules | {key: value}))
            with self.subTest(key=key), self.assertRaises(ValueError):
                export.Supervisor(self.root / "jobs", self.auth)
        real = dict(self.rules)
        real.pop("unit_test_only")
        self.auth.write_text(json.dumps(real))
        with self.assertRaisesRegex(ValueError, "canonical"):
            export.Supervisor(self.root / "jobs", self.auth)

    def test_sleep_runtime_cleanup_and_idle_not_charged(self):
        final = self.execute(self.reserve(), "import time; time.sleep(.4)")
        self.assertEqual(final["state"], "succeeded", final)
        self.assertGreater(final["charged_runtime_s"], .35)
        self.assertLess(final["charged_runtime_s"], 8)
        self.assertFalse(self.supervisor.members(final, exhaustive=True))
        with patch.object(export.base, "clock", return_value=1e12):
            self.assertEqual(self.supervisor.status()["completed_runtime_s"], final["charged_runtime_s"])

    def test_deadline_includes_cleanup(self):
        final = self.execute(self.reserve(cap=6), "import time; time.sleep(20)")
        self.assertEqual(final["state"], "failed", final)
        self.assertIn("deadline", final["details"]["reason"])
        self.assertLess(final["charged_runtime_s"], 6)
        self.assertTrue(self.supervisor.status()["halt_reason"])
        self.assertFalse(self.supervisor.members(final, exhaustive=True))

    def test_rss_monitor_failure_halts_synthetic_account(self):
        self.auth.write_text(json.dumps(self.rules | {"aggregate_cpu_tree_rss_bytes": 1}))
        self.supervisor = export.Supervisor(self.root / "jobs", self.auth)
        final = self.execute(self.reserve(), "import time; time.sleep(20)")
        self.assertEqual(final["state"], "failed")
        self.assertIn("RSS", self.supervisor.status()["halt_reason"])
        self.assertFalse(self.supervisor.members(final, exhaustive=True))

    def test_gpu_query_total_used_free_and_token_removal_without_real_query(self):
        query = MagicMock(returncode=0)
        query.__enter__.return_value = query
        query.poll.return_value = 0
        with patch.object(export.shutil, "which", return_value="/usr/bin/nvidia-smi"), \
                patch.object(export.subprocess, "Popen", return_value=query) as popen, \
                patch.object(self.supervisor, "usage", return_value=123), \
                patch.dict(export.os.environ, {"MACRO2_ACTIVE_JOB_TOKEN": "application-token"}):
            for row in ("5120,6144", "2048,8192\n1024,8192"):
                query.communicate.return_value = (row, "")
                used, total, peak = self.supervisor.graphics({})
                self.assertLessEqual(used, 5 * 1024**3)
                self.assertGreaterEqual(total - used, 1024**3)
                self.assertEqual(peak, 123)
                self.assertNotIn("MACRO2_ACTIVE_JOB_TOKEN", popen.call_args.kwargs["env"])
            for row in ("5121,8192", "4096,5000", "", "unavailable", "0,0", "1,2,3"):
                query.communicate.return_value = (row, "")
                with self.subTest(row=row), self.assertRaises((RuntimeError, ValueError)):
                    self.supervisor.graphics({})

    def test_gpu_monitor_failure_never_sets_ready_and_halts_new_account(self):
        job = self.reserve()
        self.set_job(job, state="running", owner_pid=export.os.getpid(),
            owner_start=export.base.process_start(export.os.getpid()), started_clock=export.base.clock())
        self.supervisor.rules["unit_test_only"] = False
        with patch.object(self.supervisor, "usage", return_value=123), \
                patch.object(self.supervisor, "graphics", side_effect=RuntimeError("GPU monitor unavailable")), \
                patch.object(self.supervisor, "cleanup", return_value=True):
            self.supervisor.watch(job["id"])
        live = self.supervisor.get(job["id"])
        self.assertFalse(live["watchdog_ready"])
        self.assertIn("GPU monitor unavailable", self.supervisor.status()["halt_reason"])

    def test_forked_extra_children_trip_application_process_cap(self):
        code = "import os,time; os.fork(); os.fork(); time.sleep(20)"
        final = self.execute(self.reserve(), code)
        self.assertEqual(final["state"], "failed", final)
        self.assertIn("process cap", final["details"]["reason"])
        self.assertFalse(self.supervisor.members(final, exhaustive=True))

    def test_exited_query_helper_is_not_a_process_cap_violation(self):
        import psutil
        process = subprocess.Popen([sys.executable, "-B", "-c", "pass"])
        try:
            deadline = time.monotonic() + 3
            while psutil.Process(process.pid).status() != psutil.STATUS_ZOMBIE:
                self.assertLess(time.monotonic(), deadline)
                time.sleep(.005)
            with patch.object(self.supervisor, "members", return_value=[]):
                self.assertGreater(self.supervisor.usage(dict(owner_pid=os.getpid(), pid=process.pid)), 0)
        finally:
            process.wait(timeout=2)

    def test_helper_exe_exit_race_is_ignored_but_live_wrong_helper_is_not(self):
        import psutil
        owner, watcher, helper = MagicMock(), MagicMock(), MagicMock()
        owner.pid, owner.status.return_value = 1, psutil.STATUS_RUNNING
        owner.children.return_value = []
        owner.memory_info.return_value.rss = 123
        watcher.children.return_value = [helper]
        helper.status.return_value = psutil.STATUS_RUNNING
        helper.exe.side_effect = psutil.ZombieProcess(3)
        with patch.object(psutil, "Process", side_effect=lambda pid=None: owner if pid else watcher), \
                patch.object(self.supervisor, "members", return_value=[]):
            self.assertEqual(self.supervisor.usage(dict(owner_pid=1, pid=2)), 123)
            helper.exe.side_effect = None
            helper.exe.return_value = "/tmp/unapproved-helper"
            with self.assertRaisesRegex(RuntimeError, "helper process cap"):
                self.supervisor.usage(dict(owner_pid=1, pid=2))

    def test_cleanup_requires_final_guardian_group_verification(self):
        import psutil
        helper = MagicMock(pid=99999998)
        helper.status.return_value = psutil.STATUS_RUNNING
        job = dict(watchdog_pid=99999999, watchdog_start=123.)
        with patch.object(export.base.Supervisor, "cleanup", return_value=True), \
                patch.object(export.base, "process_start", return_value=123.), \
                patch.object(psutil, "process_iter", side_effect=[[], [helper], [helper]]), \
                patch.object(psutil, "wait_procs", return_value=([], [])), \
                patch.object(export.os, "getpgid", return_value=job["watchdog_pid"]), \
                patch.object(export.os, "killpg") as killpg:
            self.assertFalse(self.supervisor.cleanup(job))
            self.assertEqual(killpg.call_count, 2)

    def test_worker_proof_does_not_install_native_guard_or_import_application(self):
        job = self.supervisor.reserve("check", dict(case="frozen_base", plan_sha256="a" * 64), export.ZERO, 8)
        code = ("import json,sys; from scripts import export_macro2_videos as e; "
            f"s=e.Supervisor({str(self.supervisor.directory)!r},{str(self.auth)!r}); "
            f"b=e.prove_worker(s.get({job['id']!r}),s); "
            "assert b.actual == e.ZERO and not b.native_guard_installed; "
            "assert 'mujoco' not in sys.modules and 'torch' not in sys.modules")
        final = self.execute(job, code)
        self.assertEqual(final["state"], "succeeded", final)

    def test_dead_watchdog_proof_rejected(self):
        job = self.reserve()
        fake = type("Proof", (), {})()
        self.set_job(job, state="running", watchdog_pid=99999999, watchdog_start=0.,
            watchdog_ready=True, watch_verified_clock=export.base.clock(), started_clock=export.base.clock())
        with patch.object(export.base, "WorkerBudget", return_value=fake), self.assertRaisesRegex(RuntimeError, "proof"):
            export.prove_worker(job, self.supervisor)

    def test_watchdog_survives_dead_launcher(self):
        job = self.reserve()
        code = ("import sys; from scripts import export_macro2_videos as e; "
            f"s=e.Supervisor({str(self.supervisor.directory)!r},{str(self.auth)!r}); "
            f"s.execute(s.get({job['id']!r}),[sys.executable,'-B','-c','import time; time.sleep(20)'])")
        launcher = subprocess.Popen([sys.executable, "-B", "-c", code], cwd=export.ROOT)
        try:
            deadline = time.monotonic() + 5
            while not self.supervisor.get(job["id"]).get("watchdog_ready"):
                self.assertLess(time.monotonic(), deadline)
                time.sleep(.03)
            launcher.kill()
            launcher.wait(timeout=2)
            while self.supervisor.get(job["id"])["state"] not in export.base.FINAL:
                self.assertLess(time.monotonic(), deadline)
                time.sleep(.03)
            final = self.supervisor.get(job["id"])
            self.assertIn("Supervisor died", final["details"]["reason"])
            self.assertTrue(self.supervisor.status()["halt_reason"])
            self.assertFalse(self.supervisor.members(final, exhaustive=True))
        finally:
            if launcher.poll() is None:
                launcher.kill()
                launcher.wait(timeout=2)
            self.supervisor.cleanup(self.supervisor.get(job["id"]))


class ExportEvidenceTests(unittest.TestCase):
    setUp = ExportBudgetTests.setUp
    reserve = ExportBudgetTests.reserve
    set_job = ExportBudgetTests.set_job

    def valid_artifacts(self):
        self.job = self.reserve()
        self.directory = Path(self.job["output"])
        self.set_job(self.job, state="running", started_clock=export.base.clock())
        self.plan = dict(provenance={"synthetic": True}, shared_camera={"distance_m": 2.},
            cases={"frozen_base": dict(frame_count=2, input_identity={"synthetic": True})})
        paths = {"video": self.directory / "frozen_base.mp4", "report": self.directory / "frozen_base.json",
            "first": self.directory / "frozen_base_first.png", "final": self.directory / "frozen_base_final.png"}
        for path in paths.values():
            path.write_bytes(b"synthetic artifact, never encoded")
        report = dict(physics_steps_executed=0, physics_certified=False, dynamics_replayed=False,
            forces_recomputed=False, check_only=False, scene_only=True, view="rear", resolution=[1280, 720],
            fps=30, frame_cursor_fidelity_checked=True, video_alignment=dict(verified=True, decoded_frame_count=2),
            input_identity={"synthetic": True}, frame_count=2, camera=self.plan["shared_camera"], shared_camera=True,
            artifacts={k: str(p) for k, p in paths.items()})
        paths["report"].write_text(json.dumps(report))
        self.result = dict(complete=True, case="frozen_base", plan_sha256="a" * 64, actual_resources=export.ZERO,
            artifact_sha256=export.verify_artifacts(self.job, self.plan), guard_violations=[], native_steps=0,
            paid_usd=0, actor=False, training=False, physics_certified=False, recorded_source_success=True,
            sources_unchanged=True, old_ledgers_unchanged=True, provenance=self.plan["provenance"],
            shared_camera=self.plan["shared_camera"])
        (self.directory / "result.json").write_text(json.dumps(self.result))
        self.supervisor.rules["unit_test_only"] = False
        self.enterContext(patch.object(export, "verify_plan", return_value=self.plan))
        return paths

    def test_complete_success_requires_and_seals_artifacts(self):
        self.valid_artifacts()
        final = self.supervisor.close(self.job["id"], "succeeded", verified_end=True)
        self.assertEqual(final["state"], "succeeded", final)
        self.assertEqual(set(final["details"]["files"]),
            {"request.json", "result.json", *self.result["artifact_sha256"]})

    def test_missing_or_empty_case_artifact_fails_and_retains_inventory(self):
        paths = self.valid_artifacts()
        paths["first"].unlink()
        paths["video"].write_bytes(b"")
        final = self.supervisor.close(self.job["id"], "succeeded", verified_end=True)
        self.assertEqual(final["state"], "failed", final)
        self.assertIn("frozen_base.mp4", final["details"]["files"])
        self.assertTrue(self.supervisor.status()["halt_reason"])

    def test_fidelity_or_artifact_hash_tampering_fails(self):
        paths = self.valid_artifacts()
        report = json.loads(paths["report"].read_text())
        report["video_alignment"]["verified"] = False
        paths["report"].write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, "fidelity"):
            export.verify_artifacts(self.job, self.plan)
        report["video_alignment"]["verified"] = True
        paths["report"].write_text(json.dumps(report))
        paths["video"].write_bytes(b"changed after worker receipt")
        final = self.supervisor.close(self.job["id"], "succeeded", verified_end=True)
        self.assertEqual(final["state"], "failed", final)
        self.assertIn("receipt/evidence", final["details"]["reason"])

    def test_inventory_changed_after_sealing_fails(self):
        self.valid_artifacts()
        inventory = self.supervisor.receipt_files(self.directory)
        (self.directory / "unexpected.mp4").write_bytes(b"not an authorized fourth video")
        final = self.supervisor.close(self.job["id"], "succeeded", verified_end=True, details=dict(files=inventory))
        self.assertEqual(final["state"], "failed", final)
        self.assertIn("inventory", final["details"]["reason"])
        self.assertIn("unexpected.mp4", final["details"]["files"])
        self.assertEqual(final["details"]["sealed_files"], inventory)

    def test_guard_violations_cannot_succeed(self):
        self.valid_artifacts()
        self.result["guard_violations"] = [{"entry": "synthetic violation"}]
        (self.directory / "result.json").write_text(json.dumps(self.result))
        final = self.supervisor.close(self.job["id"], "succeeded", verified_end=True)
        self.assertEqual(final["state"], "failed", final)

    def test_missing_result_cannot_succeed(self):
        self.valid_artifacts()
        (self.directory / "result.json").unlink()
        final = self.supervisor.close(self.job["id"], "succeeded", verified_end=True)
        self.assertEqual(final["state"], "failed", final)
        self.assertIn("frozen_base.mp4", final["details"]["files"])

    def test_failed_job_without_result_seals_failure_and_partial_output(self):
        job = self.reserve()
        directory = Path(job["output"])
        code = (f"from pathlib import Path; p=Path({str(directory)!r}); "
            "(p/'failure.json').write_text('{\"complete\":false}'); "
            "(p/'frozen_base.mp4').write_bytes(b'partial'); raise SystemExit(1)")
        final = self.supervisor.execute(job, [sys.executable, "-B", "-c", code])
        self.assertEqual(final["state"], "failed", final)
        self.assertEqual(final["details"]["files"]["frozen_base.mp4"], export.base.sha(directory / "frozen_base.mp4"))
        self.supervisor.rules["unit_test_only"] = False
        with patch.object(export, "verify_plan", side_effect=AssertionError("Failure inventory needs no plan")):
            inventory = self.supervisor.receipt_files(directory)
            self.assertEqual(inventory["failure.json"], export.base.sha(directory / "failure.json"))
            self.assertEqual(inventory["frozen_base.mp4"], export.base.sha(directory / "frozen_base.mp4"))
            with patch.object(export.base, "sha", side_effect=PermissionError("synthetic unreadable file")):
                self.assertIn("error", self.supervisor.receipt_files(directory)["failure.json"])


class ExportStaticTests(unittest.TestCase):
    def child(self, code):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
            result = subprocess.run([sys.executable, "-B", "-c", textwrap.dedent(code)], cwd=export.ROOT,
                env=dict(os.environ, EXPORT_TEST_TMPDIR=directory), capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout

    def test_exact_saved_inputs_and_old_ledgers(self):
        export.verify_inputs(json.loads(export.AUTH.read_text()))

    def test_guarded_plan_validates_all_shared_camera_streams_without_gl_or_children(self):
        self.child("""
            import json, os
            from pathlib import Path
            from unittest.mock import patch
            from scripts import export_macro2_videos as e
            provenance = dict(head=e.HEAD, source_state='synthetic_nonphysical_plan_fixture',
                git_status_porcelain='not inspected by this synthetic fixture', sources=e.base.sources())
            e.RUNS = Path(os.environ['EXPORT_TEST_TMPDIR'])
            state = e.export_guards(output=e.RUNS)
            import mujoco
            with patch.object(e, 'export_guards', return_value=state), \\
                    patch.object(e.subprocess, 'Popen', side_effect=AssertionError('No children')), \\
                    patch.object(mujoco, 'Renderer', side_effect=AssertionError('No GL')):
                plan = e.compute_plan(json.loads(e.AUTH.read_text()), provenance)
            assert plan['native_steps'] == 0 and not plan['actor'] and not plan['training']
            assert not state.violations and plan['provenance'] == provenance
            camera = plan['shared_camera']
            assert camera['azimuth_deg'] == 135 and camera['elevation_deg'] == -8
            for case in plan['cases'].values():
                assert case['frame_cursor_fidelity_checked']
                assert all(a <= b for a, b in zip(camera['minimum_world_m'], case['pose_bounds']['minimum_world_m']))
                assert all(a >= b for a, b in zip(camera['maximum_world_m'], case['pose_bounds']['maximum_world_m']))
            assert {c: s['frame_count'] for c, s in plan['cases'].items()} == {
                'frozen_base':1436, 'motor_base':1408, 'longer_5pct':1473}
            e.base.write(e.RUNS / 'plan.json', plan)
            try: e.base.write(e.RUNS / 'plan.json', plan)
            except FileExistsError: pass
            else: raise AssertionError('Plan overwritten')
            """)

    def test_fresh_dependencies_force_egl_without_context_or_helpers(self):
        self.child("""
            import os, sys
            from pathlib import Path
            from unittest.mock import patch
            from scripts import export_macro2_videos as e
            os.environ['MUJOCO_GL'] = 'glfw'
            os.environ['PYOPENGL_PLATFORM'] = 'glx'
            with patch('ctypes.util.find_library', side_effect=AssertionError('No discovery helpers')) as discovery, \\
                    patch.object(e.subprocess, 'Popen', side_effect=AssertionError('No children')) as children:
                state = e.export_guards(output=Path(os.environ['EXPORT_TEST_TMPDIR']))
                import mujoco, imageio.v2, imageio_ffmpeg
                from scripts import render_skill_sequence
                assert mujoco.GLContext.__module__ == 'mujoco.egl'
                assert mujoco.egl.EGL_DISPLAY is None
                assert 'glfw' not in sys.modules and 'torch' not in sys.modules
                assert not state.violations
                discovery.assert_not_called(); children.assert_not_called()
                assert callable(mujoco.Renderer.update_scene)
                for name in ('mj_kinematics', 'mj_comPos', 'mj_camlight'):
                    assert 'mujoco.' + name not in state.coverage
                try: e.export_guards()
                except RuntimeError: pass
                else: raise AssertionError('Preloaded dependencies accepted')
            """)

    def test_guards_block_all_step_aliases_forward_actor_and_git_children(self):
        code = ("from scripts import export_macro2_videos as e; s=e.export_guards(); "
            "import mujoco,subprocess\n"
            "for code in (\"mujoco.mj_step(None,None)\", \"mujoco._functions.mj_step1(None,None)\", "
            "\"mujoco.mj_step2(None,None)\", \"mujoco.mj_forward(None,None)\", "
            "\"mujoco._functions.mj_forward(None,None)\", "
            "\"__import__('torch')\", \"__import__('boulder_v1')\", \"subprocess.Popen(['git','status'])\"):\n"
            " try: exec(code)\n"
            " except BaseException: pass\n"
            " else: raise AssertionError('Guard bypass')\n"
            "assert len(s.violations)==8")
        self.child(code)

    def test_extended_native_entry_points_deny_before_calling_native(self):
        self.child("""
            from scripts import export_macro2_videos as e
            from scripts.run_reliability_tests import NonphysicalViolation
            state = e.export_guards()
            import mujoco
            names = ('mj_forwardSkip', 'mj_inverseSkip', 'mj_fwdPosition', 'mj_fwdVelocity',
                'mj_fwdActuation', 'mj_fwdAcceleration', 'mj_fwdConstraint', 'mj_invPosition',
                'mj_invVelocity', 'mj_invConstraint', 'mj_Euler', 'mj_RungeKutta', 'mj_implicit',
                'mj_integratePos', 'mj_normalizeQuat', 'mjd_transitionFD', 'mjd_inverseFD')
            for module in (mujoco, mujoco._functions):
                for name in names:
                    before = len(state.violations)
                    try: getattr(module, name)(None, None)
                    except NonphysicalViolation: pass
                    else: raise AssertionError('Native guard bypass: ' + name)
                    assert len(state.violations) == before + 1
            """)

    def test_filesystem_mutations_and_dir_fd_cannot_touch_protected_bytes(self):
        self.child("""
            import os
            from pathlib import Path
            from scripts import export_macro2_videos as e
            from scripts.run_reliability_tests import GuardState, NonphysicalViolation
            root = Path(os.environ['EXPORT_TEST_TMPDIR'])
            output, protected = root / 'output', root / 'protected'
            output.mkdir(); protected.mkdir(); (protected / 'sub').mkdir()
            ledger = protected / 'ledger'
            ledger.write_bytes(b'stopped-ledger-sentinel')
            local = output / 'local'; local.write_bytes(b'local')
            outside_fd = os.open(protected, os.O_RDONLY)
            inside_fd = os.open(output, os.O_RDONLY)
            ledger_fd = os.open(ledger, os.O_RDWR)
            state = GuardState(); e.child_audit(state, (), output)
            attempts = (
                lambda: ledger.write_bytes(b'changed'),
                lambda: os.open('ledger', os.O_WRONLY, dir_fd=outside_fd),
                lambda: os.unlink('ledger', dir_fd=outside_fd),
                lambda: os.rename('ledger', 'stolen', src_dir_fd=outside_fd, dst_dir_fd=inside_fd),
                lambda: os.replace('local', 'ledger', src_dir_fd=inside_fd, dst_dir_fd=outside_fd),
                lambda: os.truncate(ledger, 0), lambda: os.ftruncate(ledger_fd, 0),
                lambda: os.chmod('ledger', 0o600, dir_fd=outside_fd),
                lambda: os.utime('ledger', dir_fd=outside_fd),
                lambda: os.mkdir('new', dir_fd=outside_fd),
                lambda: os.rmdir('sub', dir_fd=outside_fd),
                lambda: os.link('ledger', 'linked', src_dir_fd=outside_fd, dst_dir_fd=inside_fd),
                lambda: os.symlink(str(ledger), output / 'alias'))
            for attempt in attempts:
                before = len(state.violations)
                try: attempt()
                except NonphysicalViolation: pass
                else: raise AssertionError('Filesystem mutation escaped')
                assert len(state.violations) == before + 1
            os.mkdir('inside', dir_fd=inside_fd)
            os.rename('local', 'renamed', src_dir_fd=inside_fd, dst_dir_fd=inside_fd)
            (output / 'renamed').write_bytes(b'allowed')
            assert ledger.read_bytes() == b'stopped-ledger-sentinel'
            assert (protected / 'sub').is_dir()
            for fd in (outside_fd, inside_fd, ledger_fd): os.close(fd)
            """)

    def test_exact_imageio_and_probe_commands_stop_before_spawn(self):
        self.child("""
            import os, sys, subprocess
            from pathlib import Path
            from unittest.mock import patch, MagicMock
            from scripts import export_macro2_videos as e
            from scripts.run_reliability_tests import NonphysicalViolation
            output = Path(os.environ['EXPORT_TEST_TMPDIR']); video = output / 'frozen_base.mp4'
            allowed = []; state = e.export_guards(allowed, output, video)
            exe = e.encoder_path(); allowed.extend((exe, '/usr/bin/ffprobe'))
            os.environ['IMAGEIO_FFMPEG_EXE'] = exe
            os.environ['MACRO2_ACTIVE_JOB_TOKEN'] = 'synthetic-token'
            class BeforeSpawn(BaseException): pass
            commands = []
            def stop(event, args):
                if event == 'subprocess.Popen':
                    commands.append(list(args[1])); raise BeforeSpawn
            sys.addaudithook(stop)
            try: subprocess.run([exe, '-hide_banner', '-encoders'], capture_output=True)
            except BeforeSpawn: pass
            import imageio.v2 as iio
            import numpy as np
            try:
                with iio.get_writer(str(video), fps=30, codec='libx264', pixelformat='yuv420p', quality=8,
                        macro_block_size=1, ffmpeg_params=['-threads', '2']) as writer:
                    writer.append_data(np.zeros((720, 1280, 3), dtype=np.uint8))
            except BeforeSpawn: pass
            from scripts import render_skill_sequence as render
            try: render._video_timing(video, 30, 2, .05, 1280, 720)
            except BeforeSpawn: pass
            assert len(commands) == 3 and not state.violations
            encode, probe = commands[1:]
            invalid = ([exe, '-version'], encode[:-1] + [str(output.parent / 'ledger')],
                encode[:-3] + ['-threads', '99', str(video)], probe + ['-show_streams'],
                [sys.executable, '-B', '-c', 'pass'])
            for command in invalid:
                try: sys.audit('subprocess.Popen', command[0], command, None, None)
                except NonphysicalViolation: pass
                else: raise AssertionError('Invalid command escaped')
            try: sys.audit('subprocess.Popen', exe, encode, None, {})
            except NonphysicalViolation: pass
            else: raise AssertionError('Token removal escaped')
            import psutil
            child = MagicMock(); child.status.return_value = psutil.STATUS_RUNNING
            with patch.object(psutil.Process, 'children', return_value=[child]):
                try: sys.audit('subprocess.Popen', exe, encode, None, None)
                except NonphysicalViolation: pass
                else: raise AssertionError('Concurrent child escaped')
            assert len(commands) == 3
            """)

    def test_early_guardian_identity_preserves_fields_and_cleans_token_free_helper(self):
        self.child("""
            import ctypes, json, os, signal, subprocess, sys, time
            from pathlib import Path
            from unittest.mock import patch
            import psutil
            from scripts import export_macro2_videos as e
            assert ctypes.CDLL(None).prctl(36, 1) == 0  # Adopt and reap the synthetic orphan.
            root = Path(os.environ['EXPORT_TEST_TMPDIR']); ready = root / 'ready'
            auth = root / 'authorization.json'
            auth.write_text(json.dumps(json.loads(e.AUTH.read_text()) | {'unit_test_only': True}))
            supervisor = e.Supervisor(root / 'jobs', auth)
            job = supervisor.reserve('check', dict(case='frozen_base', plan_sha256='a' * 64), e.ZERO, 8, frozen_sources={})
            helper = ('import os,signal,time; from pathlib import Path; '
                'assert not os.getenv("MACRO2_ACTIVE_JOB_TOKEN"); '
                'signal.signal(signal.SIGTERM,signal.SIG_IGN); '
                f'Path({str(ready)!r}).write_text(str(os.getpid())); time.sleep(20)')
            guardian = ('import subprocess,sys,time; from scripts import export_macro2_videos as e; '
                f's=e.Supervisor({str(supervisor.directory)!r},{str(auth)!r}); '
                f'j=s.get({job["id"]!r})\\n'
                'with s.db() as db: s._put(db,j | {"concurrent_watchdog_field":42})\\n'
                f'subprocess.Popen([sys.executable,"-B","-c",{helper!r}]); time.sleep(20)')
            command = [sys.executable, '-B', '-c', guardian]
            worker = ('import time; from pathlib import Path; '
                f'p=Path({str(ready)!r}); deadline=time.monotonic()+5\\n'
                'while not p.exists():\\n assert time.monotonic()<deadline; time.sleep(.01)')
            popen = subprocess.Popen
            def launch(args, **kwargs):
                process = popen(args, **kwargs)
                if args == command:
                    deadline = time.monotonic() + 5
                    while not ready.exists():
                        assert time.monotonic() < deadline
                        time.sleep(.01)
                return process
            try:
                with patch.object(supervisor, 'watcher_command', return_value=command), \\
                        patch.object(subprocess, 'Popen', side_effect=launch):
                    final = supervisor.execute(job, [sys.executable, '-B', '-c', worker])
                assert final['state'] == 'succeeded', final
                assert final['concurrent_watchdog_field'] == 42
                assert final['watchdog_pid'] > 0 and final['watchdog_start'] > 0
                assert not final.get('watchdog_ready')
                pid = int(ready.read_text())
                assert not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
            finally:
                supervisor.cleanup(supervisor.get(job['id']))
                if ready.exists():
                    pid = int(ready.read_text())
                    try: os.kill(pid, signal.SIGKILL)
                    except ProcessLookupError: pass
                    try: os.waitpid(pid, 0)
                    except ChildProcessError: pass
            """)

    def test_request_plan_sha_tampering_rejected_by_base_proof(self):
        job = dict(config={"case": "motor_base", "plan_sha256": "a" * 64})
        with self.assertRaisesRegex(RuntimeError, "config"):
            export.base.WorkerBudget.verify_request(job | {"config": job["config"] | {"plan_sha256": "b" * 64}}, job)


if __name__ == "__main__":
    unittest.main()
