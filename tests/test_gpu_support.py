"""CPU-only solver/kinematic algebra; no physics integration or GPU discovery."""
import unittest
from unittest.mock import patch
import numpy as np
import jax
import jax.numpy as jp
from boulder_v1.gpu_support import allocate,point_jacobians
from boulder_v1.support_allocation import allocate_support_forces


class GpuSupportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if jax.config.jax_platforms!="cpu":raise RuntimeError("Explicit CPU test only")
        from jax._src import xla_bridge
        p=patch.object(xla_bridge,"discover_pjrt_plugins",return_value=None);p.start();cls.addClassCleanup(p.stop)

    def fixture(self):
        points=np.array([[-.15,0.,0.],[.15,0.,0.],[-.2,0.,1.],[.2,0.,1.]])
        blocks=[]
        for p in points:
            cross=np.array([[0,-p[2],p[1]],[p[2],0,-p[0]],[-p[1],p[0],0]])
            blocks.append(np.vstack((np.eye(3),cross)))
        root=np.concatenate(blocks,axis=1);bias=np.array([0,0,700.,0,0,0.])
        nominal=np.array([[0.,0.,315],[0,0,315],[0,0,35],[0,0,35]]).ravel()
        return root,bias,nominal

    def test_legacy_and_three_point_projection_match_Native_estimate(self):
        for active in ([True]*4,[False,True,True,True]):
            root,bias,nominal=self.fixture();mask=np.repeat(active,3);root=root*mask;nominal=nominal*mask
            if not active[0]:nominal=np.array([[0.,0.,0.],[0,0,630],[0,0,35],[0,0,35]]).ravel()
            rows=np.zeros((25,12));motor_bias=np.ones(25);limits=np.ones(25)*100
            # Remove disabled coordinates for the actual Native API.
            selected=np.flatnonzero(mask);foot_indices=[i for i,a in enumerate(active[:2]) if a]
            force,_=allocate_support_forces(root[:,selected],bias,nominal[selected],
                foot_constraints={i:(np.eye(3),.9) for i in range(len(foot_indices))},
                hand_capacities={i:850. for i in range(len(foot_indices),len(foot_indices)+2)},
                motor_rows=rows[:,selected],motor_bias=motor_bias,motor_limits=limits)
            result=jax.jit(allocate)(jp.asarray(root),jp.asarray(bias),jp.asarray(nominal),jp.tile(jp.eye(3),(2,1,1)),
                jp.ones(2)*.9,jp.ones(2)*850,jp.asarray(rows),jp.asarray(motor_bias),jp.asarray(limits),jp.array(active))
            self.assertTrue(bool(result[1]));np.testing.assert_allclose(np.asarray(result[2])[selected],force,atol=1e-4)
            self.assertLess(float(result[3]),1e-8)

    def test_point_jacobian_has_correct_cross_product_and_ancestry(self):
        cdof=jp.array([[[0.,0.,1.,0.,0.,0.],[0,0,0,1.,0,0]]])
        jac=point_jacobians(jp.array([[[1.,1.]]]),cdof,jp.array([[[2.,0.,0.]]]),jp.zeros((1,1,3)))
        np.testing.assert_allclose(jac[0,0],[[0,1.],[2.,0],[0,0]])

    def test_disabled_terminal_controller_does_not_iterate_unresolved_projection(self):
        result=jax.jit(allocate)(jp.zeros((6,12)),jp.ones(6)*700,jp.zeros(12),jp.tile(jp.eye(3),(2,1,1)),jp.ones(2)*.9,
            jp.zeros(2),jp.zeros((25,12)),jp.ones(25)*100,jp.ones(25),jp.ones(4,bool),jp.asarray(False))
        self.assertTrue(bool(result[1]));self.assertEqual(int(result[4]),0);np.testing.assert_array_equal(result[0],0.)

    def test_current_pose_jacobian_and_gravity_match_Native_algebra_without_steps(self):
        import mujoco
        from boulder_v1.motor_cases import case_fixture
        for module in (mujoco,mujoco._functions):
            for name in ("mj_step","mj_step1","mj_step2"):
                self.enterContext(patch.object(module,name,side_effect=AssertionError("No Native integration")))
        model,data,_,_,seed,_=case_fixture();data.qpos[:]=seed;data.qvel[:]=0.;mujoco.mj_forward(model,data)
        ancestors=np.zeros((model.nbody,model.nv))
        for body in range(model.nbody):
            parent=body
            while parent:
                ancestors[body,model.dof_bodyid==parent]=1.;parent=int(model.body_parentid[parent])
        jac=point_jacobians(jp.asarray(ancestors[None]),jp.asarray(data.cdof[None]),jp.asarray(data.xipos[None]),
            jp.asarray(data.subtree_com[model.body_rootid][None]))
        for body in range(1,model.nbody):
            expected=np.zeros((3,model.nv));mujoco.mj_jacBodyCom(model,data,expected,None,body)
            np.testing.assert_allclose(np.asarray(jac[0,body]),expected,atol=2e-6)
        bias=-jp.einsum("nbid,b,i->nd",jac,jp.asarray(model.body_mass),jp.asarray(model.opt.gravity))
        np.testing.assert_allclose(np.asarray(bias[0]),data.qfrc_bias,atol=2e-4)

    def test_single_world_target_observation_has_the_same_362_feature_layout(self):
        from types import SimpleNamespace as S
        from boulder_v1.gpu_target_env import GpuTargetEnv
        env=object.__new__(GpuTargetEnv);env.nworld=1;env.task="transfer";env.observation_size=362;env.holds=tuple(range(8))
        env.source_holds=jp.arange(4);env.target_holds=jp.arange(4,8);env.effectors=jp.arange(4);env.effector_geoms=jp.arange(4)
        env.hold_sites=jp.arange(32).reshape(4,8);env.root_body=1;env.gear=jp.ones(25);env.ranges=jp.tile(jp.array([[-1.,1.]]),(25,1))
        env.capabilities=jp.ones(13);env.foot_normals=jp.tile(jp.array([[0.,0.,1.]]),(8,1));env.quality=jp.ones(8);env.grip_capacity=850.
        env.native=S(opt=S(gravity=np.array([0.,0.,-9.81])));env._initial_reference=jp.zeros((1,25))
        data=S(qpos=jp.zeros((1,32)).at[:,3].set(1.),qvel=jp.zeros((1,31)),xpos=jp.zeros((1,2,3)),
            xmat=jp.tile(jp.eye(3),(1,2,1,1)),site_xpos=jp.zeros((1,32,3)),site_xmat=jp.tile(jp.eye(3),(1,32,1,1)),
            geom_xmat=jp.tile(jp.eye(3),(1,4,1,1)))
        env.initial_data=data
        m=S(foot_force=jp.zeros((1,2,8)),foot_slip=jp.zeros((1,2,8)),foot_utilization=jp.zeros((1,2,8)),
            contacts=jp.zeros((1,4,8),jp.int32),hand_active=jp.ones((1,2)),hand_hold=jp.zeros((1,2),jp.int32),hand_load=jp.zeros((1,2)))
        result=env._observe(env._empty(),data,m)
        self.assertEqual(result.obs.shape,(1,362));self.assertTrue(np.isfinite(result.obs).all())
        from boulder_v1.target_control import pack_target_observation
        from boulder_v1.motor_skill import OBSERVATION_SHAPES
        values={k:np.zeros(s) for k,s in OBSERVATION_SHAPES.items() if k!="clocks"};values["support_intent_state"]=np.zeros(3)
        _,layout=pack_target_observation(values);lo,hi=layout["required_support"]
        complete=env._observe(env._empty()._replace(skill_complete=jp.ones(1,bool)),data,m)
        np.testing.assert_array_equal(complete.obs[:,lo:hi],1.)


if __name__=="__main__":unittest.main()
