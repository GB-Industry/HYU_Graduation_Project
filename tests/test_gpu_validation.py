"""New account isolation and bounded CPU-only admission tests."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from scripts import validate_gpu_rl as v


class ValidationAccountTests(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(tempfile.TemporaryDirectory(dir="/tmp/opencode")))
        self.auth=self.root/"auth.json"
        self.rules=json.loads(v.AUTH.read_text())|dict(unit_test_only=True)
        self.auth.write_text(json.dumps(self.rules))
        self.supervisor=v.Supervisor(self.root/"runs",self.auth)

    def test_separate_canonical_account_and_caps(self):
        self.assertNotEqual(v.RUNS,v.gpu.RUNS); self.assertNotEqual(v.AUTH,v.gpu.AUTH)
        self.assertEqual(self.supervisor.rules["aggregate_runtime_s"],1800)
        for key,value in (("aggregate_runtime_s",1801),("max_workers",2),("gpu_vram_bytes",5*1024**3+1)):
            self.auth.write_text(json.dumps(self.rules|{key:value}))
            with self.assertRaises(ValueError): v.Supervisor(self.root/"runs",self.auth)

    def test_modes_quotas_and_no_native_route_or_cloud(self):
        for mode in ("native_route","training","cloud","resume_old"):
            with self.assertRaises(ValueError): self.supervisor.reserve(dict(mode=mode))
        job=self.supervisor.reserve(dict(mode="learner",updates=4,horizon=128),10)
        self.assertEqual(job["quota"]["optimizer_updates"],6)
        self.assertEqual(job["quota"]["native_intervals"],0)
        self.supervisor.cancel(job["id"])
        job=self.supervisor.reserve(dict(mode="transition_parity"),10)
        self.assertEqual(job["quota"]["native_intervals"],3000)
        self.assertEqual(job["quota"]["optimizer_updates"],0)

    def test_synthetic_lifecycle_uses_new_watcher_and_exact_cleanup(self):
        job=self.supervisor.reserve(dict(mode="learner"),8)
        result=self.supervisor.execute(job,[sys.executable,"-B","-c","import time;time.sleep(.2)"])
        self.assertEqual(result["state"],"succeeded",result)
        self.assertFalse(self.supervisor.members(result,exhaustive=True))
        self.assertIn(str(v.Supervisor.worker_script),self.supervisor.watcher_command(job["id"]))

    def test_unknown_exposure_and_hard_stop_never_reopen(self):
        job=self.supervisor.reserve(dict(mode="learner"),8)
        with self.supervisor.db() as db:
            self.supervisor._put(db,job|dict(state="launching",launch_intent_clock=v.gpu.base.clock()))
        result=self.supervisor.close(job["id"],"failed",verified_end=False)
        self.assertEqual(result["state"],"uncertain")
        self.assertGreaterEqual(result["charged_runtime_s"],8)
        with self.assertRaises(RuntimeError): self.supervisor.reserve(dict(mode="learner"),8)

    def test_wrapped_cuda_allocation_and_memory_errors_classify_as_resource_stops(self):
        wrapped=ValueError("UNKNOWN: FFI callback error: RuntimeError: Failed to allocate 524288 bytes on device 'cuda:0'")
        chained=RuntimeError("Outer callback"); chained.__cause__=MemoryError()
        for error in (wrapped,chained,MemoryError(),"CUDA_ERROR_OUT_OF_MEMORY","RESOURCE_EXHAUSTED",
                "Operational buffer overflow","Warp CUDA error 2: out of memory"):
            self.assertTrue(v.gpu.resource_failure(error))
        self.assertFalse(v.gpu.resource_failure(ValueError("bad action shape")))

    def test_resource_halt_survives_failure_receipt_write_failure(self):
        from scripts.gpu_validation import write_worker_failure
        job=self.supervisor.reserve(dict(mode="learner"),8)
        with patch.object(v.gpu.base,"write",side_effect=MemoryError()),self.assertRaises(MemoryError):
            write_worker_failure(self.supervisor,job,SimpleNamespace(actual=v.gpu.ZERO),MemoryError())
        self.assertTrue(self.supervisor.status()["halt_reason"])
        with self.assertRaises(RuntimeError): self.supervisor.reserve(dict(mode="learner"),8)

    def test_finalized_resource_stop_is_append_only_idempotent_and_sticky(self):
        job=self.supervisor.reserve(dict(mode="learner"),8); directory=Path(job["output"])
        v.gpu.base.write(directory/"failure.json",dict(error="Failed to allocate 524288 bytes on device 'cuda:0'"))
        (directory/"worker.log").write_text("Warp CUDA error 2: out of memory")
        result=self.supervisor.close(job["id"],"failed",verified_end=True)
        v.gpu.base.write(directory/"supervisor.json",result)
        before={p.name:p.read_bytes() for p in directory.iterdir()}; auth=self.auth.read_bytes()
        with self.supervisor.db() as db: db.execute("INSERT INTO metadata VALUES('halt','earlier stop')")
        proof=self.supervisor.stop_from_sealed_failure(job["id"])
        self.assertEqual(self.supervisor.stop_from_sealed_failure(job["id"]),proof)
        restarted=v.Supervisor(self.supervisor.directory,self.auth)
        self.assertEqual(restarted.status()["halt_reason"],"earlier stop")
        self.assertEqual(restarted.get(job["id"]),result)
        self.assertEqual(before,{p.name:p.read_bytes() for p in directory.iterdir()})
        self.assertEqual(auth,self.auth.read_bytes())
        with self.assertRaises(RuntimeError): restarted.reserve(dict(mode="learner"),8)

    def test_both_evaluation_runs_must_be_finite_and_not_operationally_aborted(self):
        from scripts.gpu_validation import validate_evaluation
        validate_evaluation(dict(operational_abort=[False],finite=True,return_sum=[1.]))
        for metrics in (dict(operational_abort=[True],finite=True,return_sum=[1.]),
                dict(operational_abort=[False],finite=False,return_sum=[1.]),
                dict(operational_abort=[False],finite=True,return_sum=[float("nan")])):
            with self.assertRaises(RuntimeError): validate_evaluation(metrics)


if __name__=="__main__": unittest.main()
