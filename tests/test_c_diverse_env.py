import json
from dataclasses import asdict

import jax
import jax.numpy as jp
import numpy as np
import pytest

from boulder_v1.c_diverse_env import CDiverseFootEnv, _draw_cases, _reward_terms, cases


def test_bank_recipe_has_disjoint_non_nominal_goals_and_strict_progression():
    catalog = cases()
    assert [c.id for c in catalog] == list(range(len(catalog)))
    assert catalog[0].bank == "nominal"
    assert np.isclose(np.linalg.norm(catalog[0].chord_tread_m), .14)
    groups = [[c for c in catalog if c.bank == bank] for bank in ("train", "development", "final")]
    for i, group in enumerate(groups):
        starts = {c.start_tread_m for c in group}
        for others in groups[i+1:]:
            assert starts.isdisjoint(c.start_tread_m for c in others)
        bands = [[c for c in group if c.level == level] for level in range(5)]
        assert all(len(band) >= 2 for band in bands)
        for low, high in zip(bands, bands[1:]):
            assert max(np.linalg.norm(c.chord_tread_m) for c in low) < min(np.linalg.norm(c.chord_tread_m) for c in high)
            assert min(c.duration_s for c in low) > max(c.duration_s for c in high)
    assert len({c.chord_tread_m for c in catalog}) == len(catalog)
    json.dumps([asdict(c) for c in catalog], allow_nan=False)


def test_lane_rng_advances_only_on_reset_and_is_independent_of_other_lanes():
    keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.PRNGKey(73), i))(jp.arange(8))
    bank = jp.array([11, 19, 33, 0])
    draw = jax.jit(_draw_cases)
    all_keys, all_cases = draw(keys, jp.ones(8, bool), bank, jp.int32(3))
    mask = jp.array([True, False, False, True, False, True, False, False])
    selected_keys, selected_cases = draw(keys, mask, bank, jp.int32(3))
    np.testing.assert_array_equal(all_cases, selected_cases)
    np.testing.assert_array_equal(all_keys[mask], selected_keys[mask])
    np.testing.assert_array_equal(keys[~mask], selected_keys[~mask])
    assert set(np.asarray(all_cases)).issubset({11, 19, 33})
    assert len(np.unique(all_keys, axis=0)) == 8
    second, second_cases = draw(selected_keys, ~mask, bank, jp.int32(3))
    np.testing.assert_array_equal(second, all_keys)
    np.testing.assert_array_equal(second_cases[~mask], all_cases[~mask])


def test_reward_pays_new_best_only_and_guard_overrides_other_terms():
    terms = _reward_terms(jp.array([.04, .072, .005, .003]), jp.full(4, .06), jp.full(4, .1),
                          jp.array([.4, .1, .5, .5]), jp.full(4, .2), jp.array([False, False, True, True]),
                          jp.full(4, 2.), jp.array([0, 0, 0, 1]), .002)
    np.testing.assert_allclose(terms[:, :3], [[.08, .04, 0], [0, 0, 0], [.22, .06, 1], [0, 0, 0]], atol=1e-7)
    np.testing.assert_allclose(terms[:, 3:], [[-.0014, -.00003, 0]]*3 + [[0, 0, -.75]], atol=1e-7)
    assert CDiverseFootEnv.metric_names[12] == "case"
    assert len(CDiverseFootEnv.metric_names[13:]) == terms.shape[1]


@pytest.mark.skipif(jax.default_backend() != "gpu", reason="requires real MJX-Warp")
def test_warp_mixed_state_goal_feedback_and_selective_reset():
    from boulder_v1.contact_curriculum import INTEGRATION_FIELDS
    from boulder_v1.unified_body import Variant
    from boulder_v1.unified_contact import build_contact_model
    from boulder_v1.unified_layouts import make_unified_layout

    cm = build_contact_model(make_unified_layout("asymmetric_high_step"), Variant.DIRECTIONAL, shoe="toe-v1")
    env = CDiverseFootEnv(cm, 8, distribution="progressive", seed=42)
    start = env.initial(curriculum_level=4)
    ids = np.asarray(start.task.case)
    assert len(set(ids)) >= 2
    assert np.max(np.ptp(np.asarray(start.task.sole), axis=0)) > .001
    assert np.max(np.ptp(np.asarray(start.dynamics.data.qpos), axis=0)) > .001
    assert np.max(np.ptp(np.asarray(start.task.chord), axis=0)) > .002
    assert np.ptp(np.asarray(start.task.duration)) > .05
    np.testing.assert_array_equal(start.episode_metrics[:, 12], ids)

    positive = np.arange(env.n) % 2 == 0
    ep = start
    action = jp.where(positive[:, None], env.positive_action[None, :], 0.)
    for _ in range(env.horizon_steps):
        ep = env.step(ep, action)
        if bool(ep.done[positive].all()):
            break
    assert bool(ep.success[positive].all())
    assert not bool(ep.success[~positive].any())
    assert not bool(ep.operational_abort.any())
    np.testing.assert_array_equal(ep.episode_metrics[:, 12], ids)
    assert bool((ep.episode_metrics[positive, 6] <= .010).all())
    mask = np.asarray(ep.done)
    assert mask.any() and not mask.all()
    reset = jax.jit(lambda state, level: env.reset_done(state, curriculum_level=level))(ep, jp.int32(1))
    assert not bool((reset.done | reset.operational_abort).any())
    assert set(np.asarray(reset.task.case)[mask]).issubset(env.curriculum_report["eligible_cases_by_level"][1])
    np.testing.assert_array_equal(reset.ticks[mask], 0)
    assert np.all(np.any(np.asarray(reset.task.key)[mask] != np.asarray(ep.task.key)[mask], axis=1))
    for name in INTEGRATION_FIELDS:
        a, b = (getattr(state.dynamics.data, name) for state in (reset, ep))
        np.testing.assert_array_equal(a[~mask], b[~mask], err_msg=name)
    for a, b in zip(jax.tree.leaves(reset[1:]), jax.tree.leaves(ep[1:]), strict=True):
        np.testing.assert_array_equal(a[~mask], b[~mask])
    for name in ("anchors", "active_eq", "stamina", "violation_s", "cooldown_s", "support_s"):
        a, b = (getattr(state.dynamics, name) for state in (reset, ep))
        np.testing.assert_array_equal(a[~mask], b[~mask], err_msg=name)
    expected = env.reset_done(start, curriculum_level=jp.int32(1))
    np.testing.assert_array_equal(expected.task.key, start.task.key)
    print(json.dumps(dict(initial_ids=ids.tolist(), after_reset_ids=np.asarray(reset.task.case).tolist(),
                          positive_metrics=np.asarray(ep.episode_metrics)[positive].tolist(),
                          admitted=env.curriculum_report["admitted"], rejected=env.curriculum_report["rejected"],
                          rejects=[(c["id"], c["rejection"]) for c in env.curriculum_report["cases"] if not c["admitted"]])))
