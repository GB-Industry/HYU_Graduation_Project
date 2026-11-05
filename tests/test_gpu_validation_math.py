"""Exercise the validation/report/restore path with CPU math, not physics."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest


class ValidationMathTests(unittest.TestCase):
    def test_complete_validation_report_and_incremental_charges_without_gpu(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
            code=r'''
                import os,sys,types
                from pathlib import Path
                from typing import NamedTuple
                from unittest.mock import patch
                os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:2]))
                import jax
                from jax._src import xla_bridge
                patch.object(xla_bridge,'discover_pjrt_plugins',return_value=None).start()
                import jax.numpy as jp
                assert jax.default_backend()=='cpu'
                class Body(NamedTuple):
                    qpos:object; eq_active:object
                class State(NamedTuple):
                    data:object; obs:object; reward:object; done:object; success:object
                    failure:object; elapsed:object; operational_abort:object
                class MathEnv:
                    action_size=26; observation_size=3; dt=.002; decision_dt=.02
                    def __init__(self,nworld,profile,**kwargs):
                        self.nworld=nworld; self.contracts=dict(profile=profile,scope='CPU math only')
                        self.observation_layout={'separated':[0,1],'hand_active':[1,3]}
                    def reset(self):
                        n=self.nworld; z=jp.zeros(n); b=jp.zeros(n,bool)
                        return State(Body(jp.zeros((n,32)),jp.ones((n,2),bool)),jp.zeros((n,3)),z,b,b,
                            jp.zeros(n,jp.int32),z,b)
                    def step(self,s,a):
                        obs=s.obs+.01*a[:,:3]
                        return s._replace(obs=obs,data=s.data._replace(qpos=s.data.qpos.at[:,:3].set(obs)),
                            reward=1-jp.mean(a*a,axis=1),elapsed=jp.full(self.nworld,.02))
                    def reset_done(self,s): return s
                module=types.ModuleType('boulder_v1.gpu_env'); module.GpuClimbingEnv=MathEnv
                sys.modules['boulder_v1.gpu_env']=module
                class Budget:
                    def __init__(self): self.counts={}
                    def charge(self,key,n=1): self.counts[key]=self.counts.get(key,0)+n
                from scripts.gpu_validation import learner
                budget=Budget()
                result=learner(dict(nworld=2,horizon=2,updates=2,profile='baseline',graph_mode='warp',scenario='stance'),
                    budget,Path(os.environ['VALIDATION_MATH_TMP']))
                assert result['checkpoint_roundtrip_exact'] and result['guard_finite_and_KL_rejected_without_commit']
                assert result['environment_transitions']==8 and result['all_state_arrays_finite']
                assert budget.counts=={'optimizer_updates':4,'policy_decisions':20},budget.counts
                assert len(result['deterministic_evaluation'])==1
            '''
            env=dict(os.environ,JAX_PLATFORMS="cpu",CUDA_VISIBLE_DEVICES="",XLA_PYTHON_CLIENT_PREALLOCATE="false",
                VALIDATION_MATH_TMP=directory,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
            result=subprocess.run([sys.executable,"-B","-c",textwrap.dedent(code)],env=env,capture_output=True,text=True,timeout=90)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)


if __name__=="__main__": unittest.main()
