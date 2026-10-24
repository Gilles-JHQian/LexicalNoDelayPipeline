import itertools

import numpy as np
import pytest
from scipy.stats import ttest_ind

from lexical_pipeline.stats.roi_contrast import (
    assigned_welch, canonical_token_values, combine_roi, directional_ranks,
    token_label_plan,
)


def test_canonical_missing_repetitions_and_reordering():
    from lexical_pipeline.stats.window_mean import aggregate_units, temporal_means
    data = np.array([[[1., 3.]], [[3., 5.]], [[7., 9.]], [[np.nan, 1.]]])
    means, _, _, _ = temporal_means(data, [0., 1.], [0., 1.])
    v, labels, ids, _, _ = aggregate_units(means, [0, 0, 1, 1], ['a', 'a', 'b', 'b'])
    result = canonical_token_values(v[..., 0], ids, ['b', 'missing', 'a'])
    np.testing.assert_equal(result[:, 0], [8., np.nan, 3.])
    with pytest.raises(ValueError):
        canonical_token_values(v[..., 0], ids, ['a', 'a'])
    with pytest.raises(ValueError):
        canonical_token_values(v[..., 0], ids, ['a'])


def test_assigned_welch_independent_scipy_missing_counts_and_swap():
    rng = np.random.default_rng(17)
    v = rng.normal(size=(12, 7)) + 1e8
    v[[1, 3], 2] = np.nan
    plan = token_label_plan([0]*7+[1]*5, n_perm=50, seed=4)
    original = v.copy()
    actual = assigned_welch(v, plan, batch_size=11)
    for i, labels in enumerate(plan):
        expected = ttest_ind(v[labels], v[~labels], equal_var=False, nan_policy='omit').statistic
        np.testing.assert_allclose(actual['statistic'][i], expected, rtol=1e-5, atol=2e-7)
        np.testing.assert_equal(actual['n_positive'][i], np.isfinite(v[labels]).sum(axis=0))
    reverse = assigned_welch(v, ~plan)
    np.testing.assert_allclose(actual['statistic'], -reverse['statistic'], atol=1e-12)
    np.testing.assert_equal(v, original)
    order = rng.permutation(12)
    np.testing.assert_allclose(actual['statistic'], assigned_welch(v[order], plan[:, order])['statistic'], atol=1e-12)


def test_rank_ties_inf_invalid_and_row_symmetry():
    t = np.array([[2., np.inf, 0., 0.], [2., 1., 0., np.nan], [-1., -np.inf, 0., 1.]])
    p = directional_ranks(t)
    np.testing.assert_equal(p['NwWd'][:, 0], [2/3, 2/3, 1.])
    np.testing.assert_equal(p['WdNw'][:, 1], [1., 2/3, 1/3])
    assert np.all(p['NwWd'][:, 2] == 1)
    assert np.isnan(p['NwWd'][:, 3]).all()
    order = [2, 0, 1]
    np.testing.assert_equal(directional_ranks(t[order])['NwWd'], p['NwWd'][order])


def test_roi_independent_hand_calculation_and_subject_weighting():
    p = np.array([[.01, .02, .8], [.2, .3, .4], [.04, .2, .8], [.8, .9, .01]])
    subjects = ['a', 'a', 'b']
    result = combine_roi(p, subjects, min_subjects=2, min_electrodes=3)
    for method, transform in [('method1', lambda x: float(x < .05)), ('method3', lambda x: -2*np.log(x))]:
        expected = np.array([(sum(map(transform, row[:2]))/2 + transform(row[2]))/2 for row in p])
        np.testing.assert_allclose(result[method]['null'], expected[1:])
        assert result[method]['statistic'] == pytest.approx(expected[0])
        assert result[method]['p_raw'] == (1+sum(expected[1:] >= expected[0]))/len(p)
        reordered = combine_roi(p[:, [2, 0, 1]], ['b', 'a', 'a'], min_subjects=2, min_electrodes=3)
        assert reordered[method]['p_raw'] == result[method]['p_raw']
    assert result['method1']['statistic'] == .5  # not electrode-weighted 2/3
    p[2, 1] = np.nan
    invalid = combine_roi(p, subjects, min_subjects=2, min_electrodes=3)
    assert invalid['method1']['reason'] == 'invalid_partial_test'
    assert np.isnan(invalid['method1']['p_raw'])
    assert invalid['method1']['n_electrodes'] == 3


def test_null_constants_extreme_opposite_and_mixed_direction():
    labels = np.array([False]*20+[True]*20)
    plan = token_label_plan(labels, n_perm=999, seed=2)
    rng = np.random.default_rng(1)
    subjects = np.repeat(np.arange(5), 2)
    zero = assigned_welch(np.zeros((40, 10)), plan)['statistic']
    assert np.all(zero == 0)
    for p in directional_ranks(zero).values():
        assert combine_roi(p, subjects)['method1']['p_raw'] == 1.
    noise = rng.normal(size=(40, 10))
    for effect in [np.full(10, 5.), np.full(10, -5.), np.array([5., -5.]*5)]:
        t = assigned_welch(noise + labels[:, None]*effect, plan)['statistic']
        ranks = directional_ranks(t)
        for direction, sign in [('NwWd', 1), ('WdNw', -1)]:
            result = combine_roi(ranks[direction], subjects)
            for method in result:
                if np.all(effect*sign < 0):
                    assert result[method]['p_raw'] > .9
                else:
                    assert result[method]['p_raw'] < .05
        flipped = directional_ranks(assigned_welch(noise + labels[:, None]*effect, ~plan)['statistic'])
        np.testing.assert_allclose(ranks['NwWd'], flipped['WdNw'])


def test_plan_validation_and_insufficient_support():
    plan = token_label_plan([0, 0, 1, 1], n_perm=9, seed=5)
    assert np.all(plan.sum(axis=1) == 2)
    np.testing.assert_equal(plan, token_label_plan([0, 0, 1, 1], n_perm=9, seed=5))
    data = np.array([[1.], [np.nan], [3.], [4.]])
    p = directional_ranks(assigned_welch(data, plan)['statistic'])
    assert np.isnan(p['NwWd']).all()
    with pytest.raises(ValueError):
        assigned_welch(data, np.ones((4, 4)))
    result = combine_roi(np.ones((5, 2)), ['a', 'b'])
    assert result['method3']['reason'] == 'insufficient_coverage'
