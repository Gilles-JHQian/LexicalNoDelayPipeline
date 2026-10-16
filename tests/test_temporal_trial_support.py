"""Saved/visualized samples must obey the temporal inference population."""
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from lexical_pipeline.stats.temporal_cluster import (
    apply_temporal_trial_support, temporal_cluster_permutation,
)


def test_partial_formal_missingness_never_reenters_and_outside_support_is_complete():
    data = np.arange(60., dtype=float).reshape(6, 2, 5)
    data[0, 0, 2] = np.nan       # formal-incomplete cell
    data[0, 0, 0] = np.nan       # excluded trial cannot invalidate the outside point
    data[1, 0, 4] = np.inf       # retained trial invalidates this whole outside point
    before = data.copy()
    valid = np.isfinite(data[..., 1:4]).all(axis=2)
    expected = data.copy()
    expected[0, 0] = np.nan
    expected[:, 0, 4] = np.nan
    fixed = apply_temporal_trial_support(data, valid)
    assert_array_equal(fixed, expected)
    assert_array_equal(data, before)
    assert not np.shares_memory(fixed, data)
    assert np.isfinite(fixed[1:, 0, 0]).all()
    assert_array_equal(fixed[:, 1], before[:, 1])
    assert_array_equal(apply_temporal_trial_support(fixed, valid), fixed)

    labels = np.array([0, 0, 0, 1, 1, 1])
    maps = np.stack([np.random.default_rng(i).permutation(6) for i in range(19)])
    options = dict(n_perm=19, permutation_indices=maps, descriptive_extent=True)
    result = temporal_cluster_permutation(data, np.arange(5.), labels, (1, 3), **options)
    again = temporal_cluster_permutation(fixed, np.arange(5.), labels, (1, 3), **options)
    assert_array_equal(result['trial_valid'], valid)
    for name in result:
        assert_array_equal(result[name], again[name], err_msg=name)
    assert_array_equal(result['n_positive'][0], [3, 3, 3, 3, 0])
    assert_array_equal(result['n_negative'][0], [2, 2, 2, 2, 0])


def test_empty_and_all_excluded_support_remain_shape_stable():
    empty = apply_temporal_trial_support(np.empty((0, 2, 5)), np.empty((0, 2), bool))
    assert empty.shape == (0, 2, 5)
    data = np.ones((3, 2, 5))
    assert np.isnan(apply_temporal_trial_support(data, np.zeros((3, 2), bool))).all()
    assert_array_equal(data, np.ones_like(data))


@pytest.mark.parametrize('mask', [np.ones((2, 1), bool), np.ones((3, 2), int),
                                  np.full((3, 2), np.nan)])
def test_misaligned_or_nonboolean_support_is_rejected(mask):
    with pytest.raises(ValueError, match='boolean trial/channel support'):
        apply_temporal_trial_support(np.ones((3, 2, 5)), mask)
