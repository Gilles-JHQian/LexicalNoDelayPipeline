import numpy as np
import pytest
from scipy import stats
from lexical_pipeline.stats.window_response import window_trial_means, one_sample_summary, task_interaction


def test_window_boundary_nan_and_no_zero_imputation():
    times = np.arange(-.5, 1.01, .25)
    data = np.arange(28, dtype=float).reshape(2, 2, 7)
    data[1, 0, 4] = np.nan
    mean, count, ix = window_trial_means(data, times, (.5, .9))
    np.testing.assert_array_equal(ix, [4, 5])
    assert mean[0, 0] == 4.5 and np.isnan(mean[1, 0]) and count[1, 0] == 1
    with pytest.raises(ValueError, match='outside'):
        window_trial_means(data, times, (-1, 0))


def test_paired_statistic_matches_scipy():
    a = np.array([1, 3, 2, 5, 4.])
    b = np.array([2, 4, 5, 6, 8.])
    r = one_sample_summary(b-a)
    expected = stats.ttest_rel(b, a)
    assert r['t'] == pytest.approx(expected.statistic)
    assert r['p'] == pytest.approx(expected.pvalue)
    assert r['ci_low'] < r['estimate'] < r['ci_high']
    assert one_sample_summary([1, 1, 1])['status'] == 'zero_variance'


def test_two_task_interaction_is_squared_paired_t():
    x = np.array([[1, 2], [3, 5], [2, 5], [4, 5], [3, 7.]])
    r = task_interaction(x)
    t = stats.ttest_rel(x[:, 1], x[:, 0])
    assert r['f'] == pytest.approx(t.statistic**2)
    assert r['p'] == pytest.approx(t.pvalue)


def test_three_task_null_and_interaction_recovery():
    rng = np.random.default_rng(227)
    rejection = []
    for _ in range(500):
        shared = rng.normal(size=(22, 1))*3
        x = shared + rng.normal(size=(22, 3))
        rejection.append(task_interaction(x)['p'] < .05)
    assert .02 < np.mean(rejection) < .08
    x = rng.normal(size=(22, 3))
    x[:, 2] += 3
    assert task_interaction(x)['p'] < .001
    assert task_interaction(x)['p'] == pytest.approx(task_interaction(x[:, ::-1])['p'])
    assert task_interaction(np.ones((10, 3)))['status'] == 'singular_covariance'
    with pytest.raises(ValueError):
        task_interaction([[1, np.nan], [2, 3]])
