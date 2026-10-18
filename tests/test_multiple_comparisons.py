import numpy as np
import pytest
from lexical_pipeline.stats.multiple_comparisons import benjamini_hochberg


def test_step_up_ties_order_and_preservation():
    # Rank 1 fails .05/4, but rank 2 passes 2*.05/4: both must be kept.
    p = np.array([.9, .02, .02, .2])
    original = p.copy()
    result = benjamini_hochberg(p, alpha=.05)
    np.testing.assert_allclose(result.p_adjusted, [.9, .04, .04, 4*.2/3])
    np.testing.assert_array_equal(result.reject, [False, True, True, False])
    assert result.family_size == 4 and result.raw_p_cutoff == .02
    np.testing.assert_array_equal(p, original)
    order = [2, 0, 3, 1]
    shuffled = benjamini_hochberg(p[order], alpha=.05)
    np.testing.assert_array_equal(shuffled.p_adjusted, result.p_adjusted[order])


@pytest.mark.parametrize('p, expected', [([], []), ([.8, 1], [False, False]),
    ([0, .001], [True, True]), ([.05], [True])])
def test_empty_none_all_and_inclusive_boundary(p, expected):
    result = benjamini_hochberg(p, alpha=.05)
    np.testing.assert_array_equal(result.reject, expected)
    assert result.family_size == len(p)
    if not any(expected):
        assert result.raw_p_cutoff is None


@pytest.mark.parametrize('p', [[np.nan], [np.inf], [-.1], [1.1], [[.2]],
                               [.2+0j], ['.1'], [True]])
def test_invalid_p_fails_closed(p):
    with pytest.raises(ValueError):
        benjamini_hochberg(p, alpha=.05)


@pytest.mark.parametrize('alpha', [0, 1, np.nan, np.inf, [.05], True, '.05'])
def test_invalid_alpha(alpha):
    with pytest.raises(ValueError):
        benjamini_hochberg([.01], alpha=alpha)


def test_independent_statsmodels_reference():
    from statsmodels.stats.multitest import multipletests
    p = np.r_[np.linspace(0, .02, 20), np.linspace(.03, 1, 81)]
    expected_reject, expected_q, _, _ = multipletests(p, alpha=.05, method='fdr_bh')
    result = benjamini_hochberg(p, alpha=.05)
    np.testing.assert_allclose(result.p_adjusted, expected_q, atol=1e-15)
    np.testing.assert_array_equal(result.reject, expected_reject)
