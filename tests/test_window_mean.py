import h5py
import numpy as np
import pytest
from scipy.signal import fftconvolve
from scipy.stats import ttest_ind

from lexical_pipeline.stats.window_mean import aggregate_units, temporal_means, window_mean_permutation
from lexical_pipeline.stats.window_mean_io import write_window_mean_stats


def maps_for(count, draws=99):
    generator = np.random.default_rng(235)
    return np.asarray([generator.permutation(count) for index in range(draws)])


@pytest.mark.parametrize('width', [5, 16])
def test_running_means_match_direct_and_fft(width):
    data = np.random.default_rng(5).normal(size=(9, 3, 31))
    times = np.arange(31) / 128
    means, starts, stops, valid = temporal_means(data, times, (0, times[-1]), width_samples=width, step_samples=3)
    direct = np.stack([data[..., start:stop + 1].mean(axis=-1) for start, stop in zip(starts, stops)], axis=-1)
    fft = fftconvolve(data, np.ones((1, 1, width)) / width, mode='valid', axes=-1)[..., ::3]
    np.testing.assert_allclose(means, direct, atol=1e-14)
    np.testing.assert_allclose(means, fft, atol=1e-14)
    assert valid.all()


@pytest.mark.parametrize('width', [3, 4])
def test_unequal_welch_and_frozen_permutation_equivalence(width):
    data = np.random.default_rng(11).normal(size=(9, 3, 11))
    labels = np.arange(9) < 3
    mappings = maps_for(9)
    times = np.arange(11.)
    result = window_mean_permutation(data, times, labels, (0, 10), width_samples=width,
                                     step_samples=2, n_perm=99, permutation_indices=mappings,
                                     channel_batch=2, permutation_batch=7)
    smoothed = np.stack([data[..., start:start + width].mean(axis=-1) for start in range(0, 12-width, 2)], axis=-1)
    observed = ttest_ind(smoothed[labels], smoothed[~labels], axis=0, equal_var=False).statistic
    null = []
    for mapping in mappings:
        shuffled = labels[mapping]
        recomputed = np.stack([data[..., start:start + width].mean(axis=-1) for start in range(0, 12-width, 2)], axis=-1)
        null.append(np.max(np.abs(ttest_ind(recomputed[shuffled], recomputed[~shuffled], axis=0, equal_var=False).statistic), axis=-1))
    null = np.asarray(null)
    expected_p = (1 + (null[..., None] >= np.abs(observed)).sum(axis=0)) / 100
    np.testing.assert_allclose(result['statistic'], observed, atol=1e-12)
    np.testing.assert_allclose(result['null_max_abs_t'], null, atol=1e-12)
    np.testing.assert_allclose(result['pvalues'], expected_p)
    np.testing.assert_array_equal(result['n_positive'], 3)
    np.testing.assert_array_equal(result['n_negative'], 6)


def test_token_weighting_missingness_and_blocks():
    values = np.array([1., 3., 9., 12., 15.])[:, None, None]
    values = np.repeat(values, 5, axis=-1)
    values[0, 0, 2] = np.nan
    means, starts, stops, valid = temporal_means(values, np.arange(5.), (0, 4), width_samples=3)
    assert not valid[0, 0]
    assert np.isnan(means[0]).all()
    averaged, labels, units, inverse, blocks = aggregate_units(means, [0, 0, 1, 1, 0], ['a', 'a', 'b', 'c', 'd'])
    np.testing.assert_allclose(averaged[:, 0, 0], [3, 9, 12, 15])
    with pytest.raises(ValueError, match='single label'):
        aggregate_units(means, [0, 1, 1, 1, 0], ['a', 'a', 'b', 'c', 'd'])
    with pytest.raises(ValueError, match='blocks'):
        window_mean_permutation(values, np.arange(5.), [0, 0, 1, 1, 0], (0, 4),
                                blocks=[0, 0, 1, 1, 1], n_perm=99, permutation_indices=maps_for(5))


@pytest.mark.parametrize('width', [None, 3])
def test_empty_invalid_zero_variance_and_h5_contract(tmp_path, width):
    data = np.zeros((6, 3, 7))
    data[:, 1] = np.nan
    labels = np.arange(6) < 3
    result = window_mean_permutation(data, np.arange(7.), labels, (0, 6), width_samples=width,
                                     n_perm=99, permutation_indices=maps_for(6))
    assert np.isnan(result['pvalues'][1]).all()
    np.testing.assert_array_equal(result['pvalues'][[0, 2]], 1)
    with h5py.File(tmp_path / 'result.h5', 'w') as handle:
        names = write_window_mean_stats(handle, result, np.arange(7.), ['a', 'b', 'c'], 'NwWd')
        assert names == []
        assert handle['sig_ch_names'].asstr()[:].tolist() == []
        assert ('mask' in handle) == (width is not None)
        assert ('sig_window_indices' in handle) == (width is not None)
        if width is not None:
            assert handle['mask'].shape == (3, 7)
            assert not handle['mask'][:, [0, 6]].any()
            assert np.isnan(handle['pvals'][:, [0, 6]]).all()


def test_direction_and_biphasic_cancellation():
    generator = np.random.default_rng(6)
    data = generator.normal(scale=.2, size=(24, 2, 21))
    labels = np.arange(24) < 12
    data[labels, 0, :10] += 5
    data[labels, 0, 11:] -= 5
    data[labels, 1] -= 4
    options = dict(n_perm=99, permutation_indices=maps_for(24))
    whole = window_mean_permutation(data, np.arange(21.), labels, (0, 20), **options)
    sliding = window_mean_permutation(data, np.arange(21.), labels, (0, 20), width_samples=3, **options)
    assert not whole['significant'][0, 0]
    assert whole['significant'][1, 0] and whole['effect'][1, 0] < 0
    assert (sliding['significant'][0] & (sliding['effect'][0] > 0)).any()
    assert (sliding['significant'][0] & (sliding['effect'][0] < 0)).any()


def test_known_null_calibration():
    data = np.random.default_rng(235).normal(size=(30, 200, 15))
    labels = np.arange(30) < 11
    for width in (None, 3):
        result = window_mean_permutation(data, np.arange(15.), labels, (0, 14), width_samples=width,
                                         n_perm=199, permutation_indices=maps_for(30, 199))
        rate = result['significant'].any(axis=1).mean()
        assert rate < .10


@pytest.mark.parametrize('width,step', [(0, 1), (13, 1), (3, 0), (None, 2)])
def test_invalid_support(width, step):
    with pytest.raises(ValueError):
        temporal_means(np.ones((4, 2, 11)), np.arange(11.), (0, 10), width_samples=width, step_samples=step)


def test_tiny_groups_are_explicit_and_replay_maps_validated():
    data = np.random.default_rng(2).normal(size=(4, 1, 5))
    result = window_mean_permutation(data, np.arange(5.), [0, 0, 0, 1], (0, 4),
                                     n_perm=99, permutation_indices=maps_for(4))
    assert np.isnan(result['pvalues']).all()
    assert not result['significant'].any()
    with pytest.raises(ValueError, match='mappings'):
        window_mean_permutation(data, np.arange(5.), [0, 0, 1, 1], (0, 4),
                                n_perm=1, permutation_indices=np.zeros((1, 4), dtype=int))


def test_extreme_separation_keeps_small_variance_accurate():
    data = np.random.default_rng(23).normal(scale=.0001, size=(20, 2, 15))
    labels = np.arange(20) < 7
    data[labels] += 10
    result = window_mean_permutation(data, np.arange(15.), labels, (0, 14),
                                     n_perm=99, permutation_indices=maps_for(20))
    means = data.mean(axis=-1)
    expected = ttest_ind(means[labels], means[~labels], axis=0, equal_var=False).statistic
    np.testing.assert_allclose(result['statistic'][:, 0], expected, rtol=1e-9)


def test_125ms_even_center_h5_axis(tmp_path):
    times = np.arange(129) / 128
    data = np.random.default_rng(125).normal(size=(12, 2, len(times)))
    result = window_mean_permutation(data, times, np.arange(12) < 5, (0, 1),
        width_samples=16, step_samples=1, n_perm=19, permutation_indices=maps_for(12, 19))
    assert result['statistic'].shape == (2, 114)
    np.testing.assert_allclose(result['center_times'], (np.arange(114) + 7.5) / 128)
    with h5py.File(tmp_path/'even.h5', 'w') as h:
        write_window_mean_stats(h, result, times, ['a', 'b'], 'NwWd')
        np.testing.assert_allclose(h['times'][7:121], h['window_times'][:])
        np.testing.assert_array_equal(h['source_times'][:], times)
        np.testing.assert_allclose(h['times'][:], times + .5/128)
        np.testing.assert_allclose(np.diff(h['support_seconds'][:], axis=1), 15/128)
        assert np.isnan(h['pvals'][:, :7]).all()
        assert np.isnan(h['pvals'][:, 121:]).all()

@pytest.mark.parametrize('width', [None, 16])
def test_directional_shared_welch_matches_independent_scipy(tmp_path, monkeypatch, width):
    from lexical_pipeline.stats import window_mean as module
    rng = np.random.default_rng(213235)
    data = rng.exponential(size=(11, 3, 25))
    data[0, 1] = np.nan
    labels = np.arange(11) < 4
    times = np.arange(25) / 128
    mappings = maps_for(11, 39)
    options = dict(width_samples=width, n_perm=39, permutation_indices=mappings,
                   channel_batch=2, permutation_batch=7)
    calls = []
    original = module._welch
    def counted(*args):
        calls.append(1)
        return original(*args)
    monkeypatch.setattr(module, '_welch', counted)
    old = module.window_mean_permutation(data, times, labels, (0, times[-1]), **options)
    old_calls = len(calls)
    calls.clear()
    result = module.window_mean_permutation(data, times, labels, (0, times[-1]),
                                           inference='separate-directions', **options)
    assert len(calls) == old_calls
    np.testing.assert_array_equal(result['permutation_indices'], old['permutation_indices'])
    np.testing.assert_allclose(result['pvalues'], old['pvalues'])
    starts, stops = result['support_start_indices'], result['support_stop_indices']
    direct = np.stack([data[..., a:b+1].mean(-1) for a, b in zip(starts, stops)], axis=-1)
    observed = ttest_ind(direct[labels], direct[~labels], axis=0, equal_var=False,
                         nan_policy='omit').statistic
    shuffled = np.stack([ttest_ind(direct[labels[m]], direct[~labels[m]], axis=0,
                          equal_var=False, nan_policy='omit').statistic for m in mappings])
    for name, sign in [('NwWd', 1), ('WdNw', -1)]:
        null = np.max(sign * shuffled, axis=-1)
        target = sign * observed
        expected = (1 + ((null[..., None] >= target) |
                         np.isclose(null[..., None], target, rtol=1e-12, atol=0)).sum(0)) / 40
        view = result['directions'][name]
        np.testing.assert_allclose(view['null_max_t'], null, atol=1e-12)
        np.testing.assert_allclose(view['pvalues'], expected)
        with h5py.File(tmp_path / (name + '.h5'), 'w') as h:
            write_window_mean_stats(h, result, times, ['a', 'b', 'c'], name)
            assert h.attrs['tails'] == sign
            assert h.attrs['method_version'] == 'window_mean_directional_v2'
            np.testing.assert_allclose(h['permutation_audit/null_max_t'][:], null, atol=1e-12)
            actual = h['pvals'][:] if width is None else h['window_pvals'][:]
            np.testing.assert_allclose(actual, expected[:, 0] if width is None else expected)
    reverse = module.window_mean_permutation(data, times, ~labels, (0, times[-1]),
                                             inference='separate-directions', **options)
    np.testing.assert_allclose(result['directions']['NwWd']['pvalues'],
                               reverse['directions']['WdNw']['pvalues'])


def test_directional_invalid_null_is_conservative():
    data = np.random.default_rng(3).normal(size=(6, 2, 7))
    data[2:, 0] = np.nan
    result = window_mean_permutation(data, np.arange(7.), np.arange(6) < 3, (0, 6),
        n_perm=99, permutation_indices=maps_for(6), inference='separate-directions')
    for view in result['directions'].values():
        assert np.isinf(view['null_max_t'][:, 0]).all()
        assert np.isnan(view['pvalues'][0]).all()
