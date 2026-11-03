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


@pytest.mark.parametrize('weighting', ['subject_equal', 'electrode_equal'])
def test_null_constants_extreme_opposite_and_mixed_direction(weighting):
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
            result = combine_roi(ranks[direction], subjects, fisher_weighting=weighting)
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


def test_direct_fisher_unequal_coverage_and_exact_subject_contributions():
    p = np.array([[.001, .001, .9], [.2, .2, .0001], [.5, .5, .5], [1., 1., 1.]])
    kw = dict(min_subjects=2, min_electrodes=3)
    old = combine_roi(p, ['a', 'a', 'b'], **kw)
    new = combine_roi(p, ['a', 'a', 'b'], fisher_weighting='electrode_equal', **kw)
    expected = np.array([sum(-2*np.log(value) for value in row) for row in p])
    np.testing.assert_allclose(new['method3']['null'], expected[1:])
    assert new['method3']['statistic'] == pytest.approx(expected[0])
    assert new['method3']['p_raw'] == .25
    assert old['method3']['p_raw'] == .5  # changing relative weights changes ranks
    np.testing.assert_allclose(new['method3']['subject_statistic'], [-4*np.log(.001), -2*np.log(.9)])
    for key in old['method1']:
        np.testing.assert_equal(old['method1'][key], new['method1'][key])
    reordered = combine_roi(p[:, [2, 0, 1]], ['z', 'x', 'x'], fisher_weighting='electrode_equal', **kw)
    np.testing.assert_allclose(reordered['method3']['null'], new['method3']['null'])
    assert reordered['method3']['p_raw'] == new['method3']['p_raw']


def test_direct_fisher_balanced_coverage_scale_ties_and_fixed_invalidity():
    p = directional_ranks(np.random.default_rng(52).normal(size=(101, 6)))['NwWd']
    kw = dict(min_subjects=3, min_electrodes=6)
    subjects = np.repeat(['a', 'b', 'c'], 2)
    old = combine_roi(p, subjects, **kw)['method3']
    new = combine_roi(p, subjects, fisher_weighting='electrode_equal', **kw)['method3']
    np.testing.assert_allclose(new['null'], old['null']*6)
    assert new['statistic'] == pytest.approx(old['statistic']*6)
    assert new['p_raw'] == old['p_raw']
    tied = combine_roi(np.full((10, 6), .5), subjects, fisher_weighting='electrode_equal', **kw)['method3']
    assert tied['p_raw'] == 1.
    p[10, 0] = np.nan
    invalid = combine_roi(p, subjects, fisher_weighting='electrode_equal', **kw)['method3']
    assert invalid['reason'] == 'invalid_partial_test' and np.isnan(invalid['p_raw'])
    assert invalid['n_electrodes'] == 6 and invalid['invalid_electrodes'] == 1
    empty = combine_roi(np.empty((10, 0)), [], fisher_weighting='electrode_equal')['method3']
    assert empty['reason'] == 'insufficient_coverage' and np.isnan(empty['statistic'])
    with pytest.raises(ValueError, match='Fisher weighting'):
        combine_roi(p, subjects, fisher_weighting='direct_typo')


@pytest.mark.parametrize('direction,sign', [('NwWd', 1), ('WdNw', -1)])
def test_sum_t_cancellation_direction_and_common_adapter(direction, sign):
    from lexical_pipeline.stats.roi_contrast import combine_statistics
    t = np.array([[8., -6., 1.], [3., -2., 0.], [-4., 5., 1.], [2., -3., 0.]])
    p = directional_ranks(t)[direction]
    kw = dict(min_subjects=2, min_electrodes=3, fisher_weighting='electrode_equal')
    actual = combine_statistics(p, ['a','a','b'], methods=['method1','method3','sum_t'],
                                signed_t=t, direction=direction, **kw)
    legacy = combine_roi(p, ['a','a','b'], **kw)
    for method in legacy:
        for key in legacy[method]: np.testing.assert_equal(actual[method][key], legacy[method][key])
    expected = sign*np.array([3.,1.,2.,-1.])
    np.testing.assert_equal(actual['sum_t']['null'], expected[1:])
    assert actual['sum_t']['statistic'] == expected[0]
    assert actual['sum_t']['p_raw'] == (1+sum(expected[1:]>=expected[0]))/4
    np.testing.assert_equal(actual['sum_t']['subject_statistic'],sign*np.array([2.,1.]))
    order = [2, 0, 3, 1]
    reordered = combine_statistics(p[order], ['a','a','b'], methods=['sum_t'],
                                   signed_t=t[order], direction=direction, **kw)['sum_t']
    np.testing.assert_equal(np.r_[reordered['statistic'], reordered['null']], expected[order])


@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
def test_sum_t_fixed_nonfinite_members(value):
    from lexical_pipeline.stats.roi_contrast import combine_statistics
    t = np.ones((4, 3)); t[2, 1] = value
    result = combine_statistics(directional_ranks(t)['NwWd'], ['a','a','b'],
                                signed_t=t, methods=['sum_t'], min_subjects=2,
                                min_electrodes=3)['sum_t']
    assert result['reason'] == 'nonfinite_signed_t' and np.isnan(result['p_raw'])
    assert result['n_electrodes'] == 3 and result['invalid_electrodes'] == 1


def test_sum_t_empty_ties_extreme_and_selection_validation():
    from lexical_pipeline.stats.roi_contrast import combine_statistics, validate_methods
    def calc(t, subjects, **kw):
        return combine_statistics(directional_ranks(t)['NwWd'], subjects,
                                  signed_t=t, methods=['sum_t'], **kw)['sum_t']
    assert calc(np.empty((4,0)), [])['reason'] == 'insufficient_coverage'
    assert calc(np.zeros((4,10)), np.repeat(range(5),2))['p_raw'] == 1
    t = np.full((4,10), 1e308)
    assert calc(t, np.repeat(range(5),2))['reason'] == 'nonfinite_combined_statistic'
    t = np.full((4,10), 1e100)
    assert calc(t, np.repeat(range(5),2))['status'] == 'ok'  # no arbitrary clipping
    for methods in [[], ['sum_t','sum_t'], ['abs_t'], 'sum_t']:
        with pytest.raises(ValueError): validate_methods(methods)
