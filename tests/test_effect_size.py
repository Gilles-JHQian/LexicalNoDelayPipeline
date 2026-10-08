import numpy as np
import pytest

from lexical_pipeline.stats.effect_size import dprime, dprime_from_moments


def test_unequal_counts_use_equal_class_sample_variances():
    a = np.array([[1., 4.], [3., 8.], [5., 12.]])
    b = np.array([[0., 1.], [2., 3.]])
    effect, moments = dprime(a, b)
    np.testing.assert_allclose(effect, [2 / np.sqrt(3), 6 / 3])
    np.testing.assert_array_equal(moments['count_first'], [3, 3])
    np.testing.assert_allclose(moments['variance_first'], [4, 16])


def test_direction_and_positive_affine_invariance():
    rng = np.random.default_rng(12)
    a, b = rng.normal(size=(7, 3, 5)), rng.normal(size=(4, 3, 5))
    effect, _ = dprime(a, b)
    reverse, _ = dprime(b, a)
    transformed, _ = dprime(3 * a + 20, 3 * b + 20)
    np.testing.assert_allclose(reverse, -effect)
    np.testing.assert_allclose(transformed, effect, atol=1e-14)


def test_missing_and_zero_variance_stay_undefined():
    a = [[1., 2., np.nan, 1.], [3., np.nan, np.nan, 1.]]
    b = [[0., 1., 2., 2.], [2., 3., 4., 2.]]
    effect, moments = dprime(a, b)
    assert np.isfinite(effect[0])
    assert np.isnan(effect[1:]).all()
    np.testing.assert_array_equal(moments['count_first'], [2, 1, 0, 2])
    with pytest.raises(ValueError, match='Infinite'):
        dprime([[np.inf], [1]], [[0], [1]])


def test_moment_shape_and_negative_variance():
    assert np.isnan(dprime_from_moments(1, -1, 0, 3))
    with pytest.raises(ValueError, match='Non-trial'):
        dprime(np.zeros((3, 2)), np.zeros((5, 1)))
