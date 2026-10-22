"""Signed semi-NMF projection and missing-channel scientific contract."""
import numpy as np
from lexical_pipeline.decomposition.projection import project_trials


def test_signed_projection_recovers_negative_coefficients_with_missing_channels():
    W = np.array([[1., 0.], [0., 1.], [1., 1.], [.2, .7]])
    C = np.array([[[1., -2., 3.], [-4., 2., -1.]],
                  [[-1., 1., -3.], [2., -2., 4.]]])
    X = np.einsum('ek,nkt->net', W, C)
    X[1, 0] = np.nan
    actual, info = project_trials(X, W, method='least_squares')
    np.testing.assert_allclose(actual, C, atol=1e-6)
    np.testing.assert_array_equal(info['n_channels_used'], [[4, 4], [3, 3]])
    nnls, _ = project_trials(X, W, method='nnls')
    assert np.all(nnls >= 0) and not np.allclose(nnls, C)


def test_rank_deficient_projection_is_minimum_norm():
    W = np.ones((3, 2))
    X = np.array([[[-2., 4.]] * 3])
    C, _ = project_trials(X, W, method='least_squares')
    np.testing.assert_allclose(C[0], [[-1., 2.], [-1., 2.]])
