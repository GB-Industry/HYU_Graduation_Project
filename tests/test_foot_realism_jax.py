"""Explicit CPU JAX namespace compatibility, not GPU-runtime validation."""
import unittest
from unittest.mock import patch
import jax
import jax.numpy as jp
import numpy as np
from boulder_v1.foot_realism import shoe_orientation,contact_style,signed_load_sharing,normalized_effort,shoe_plane_clearance


class FootFeatureJaxTests(unittest.TestCase):
    def test_batched_features_jit_without_host_conversions(self):
        if jax.config.jax_platforms!="cpu":raise RuntimeError("JAX_PLATFORMS=cpu required")
        from jax._src import xla_bridge
        with patch.object(xla_bridge,"discover_pjrt_plugins",return_value=None):
            self.assertEqual(jax.default_backend(),"cpu")
            def measure(points,weights):
                style=contact_style(points,weights,jp.zeros((2,3)),jp.broadcast_to(jp.eye(3),(2,3,3)),
                    jp.ones((2,3)),xp=jp)
                orient=shoe_orientation(jp.broadcast_to(jp.eye(3),(2,3,3)),xp=jp)
                loads=signed_load_sharing(jp.zeros((2,2,3)),jp.zeros((2,2,3)),800.,xp=jp)
                effort=normalized_effort(jp.ones((2,10)),jp.ones(10)*2,xp=jp)
                clearance=shoe_plane_clearance(jp.array([[0.,0.,.038]]*2),jp.broadcast_to(jp.eye(3),(2,3,3)),
                    jp.array([.04,.095,.018]),jp.zeros(3),jp.array([0.,0.,1.]),xp=jp)
                return style,orient,loads,effort,clearance
            output=jax.jit(measure)(jp.array([[[1.,0.,-1.]]]*2),jp.ones((2,1))*50)
            np.testing.assert_array_equal(output[0]["dominant_medial"],[True,True])
            np.testing.assert_allclose(output[3],[2.5,2.5])
            np.testing.assert_allclose(output[4],[.02,.02],atol=1e-8)


if __name__=="__main__":unittest.main()
