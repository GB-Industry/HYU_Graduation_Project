import jax
import jax.numpy as jp
import numpy as np

from boulder_v1.c_release_env import gates
from scripts.run_c_transfer_queue import Queue, QueueError
import pytest


def test_unload_uses_one_frozen_reference_and_worst_of_three_solves():
    load = jp.array([[16., 16., 16.], [16., 17., 16.], [16., 16., 16.]])
    f0 = jp.full(3, 85.)
    gap = jp.full((3, 3), -.001)
    rows = jp.ones((3, 3), int)
    low, clear = jax.jit(gates)(load, f0, gap, rows, jp.array([True, True, False]))
    np.testing.assert_array_equal(low, [True, False, False])
    assert not np.asarray(clear).any()


def test_zero_load_and_lost_manifold_do_not_alone_prove_separation():
    load = jp.zeros((3, 4)).at[0, 3].set(.01)
    gap = jp.full((3, 4), .004).at[2, 0].set(.00019)
    rows = jp.zeros((3, 4), int).at[1, 1].set(1)
    low, clear = jax.jit(gates)(load, jp.full(4, 85.), gap, rows, jp.ones(4, bool))
    np.testing.assert_array_equal(clear, [False, False, True, False])
    assert not np.asarray(low).any()


def test_unresolved_pilot_requires_admitted_loaded_cases_with_measured_progress():
    native = dict(model_sha256="test-plant", departure_observed=True, equilibrium={"loaded_without_3": dict(
        status="feasible", free_root_residual=[0.]*6, torque_targets_Nm=[0.]*27)})
    warp = dict(connected=False, optimizer_updates=0, admission=dict(bank="train", family="release_loaded",
        layout="c_release_high_step", model_sha256="test-plant", cases=[dict(case_id=i, admitted=True) for i in (418, 419)]),
        episodes=[dict(case=i, metrics=dict(initial_source_n=80., full_reference_n=85.,
                  minimum_clean_source_n=10., reward_unload=.30)) for i in (418, 419)])
    assert Queue.validate_release_evidence(native, warp)["case_ids"] == [418, 419]
    warp["episodes"][0]["metrics"]["initial_source_n"] = 30.
    with pytest.raises(QueueError, match="Insufficient measured"):
        Queue.validate_release_evidence(native, warp)
