"""Numerical and provenance contract for HGA normalization and cell QC."""
import json

import mne
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from lexical_pipeline.stats.hga import (
    trial_level_outlier_removal, zscore_against_baseline,
)


def epochs(data, names=None, kinds=None, annotations=None, tmin=0.):
    data = np.asarray(data, dtype=float)
    if data.ndim == 2:
        data = data[:, None, :]
    n, c, _ = data.shape
    names = names or [f'C{i}' for i in range(c)]
    info = mne.create_info(names, 10., kinds or ['seeg'] * c)
    events = np.column_stack([np.arange(n) * 100, np.zeros(n, int), np.ones(n, int)])
    return mne.EpochsArray(data, info, events=events, event_id={'task': 1},
                           tmin=tmin, verbose=False,
                           metadata=pd.DataFrame({'resp_annotation': annotations or ['CORRECT'] * n}))


def baseline(c=1):
    return epochs(np.tile(np.array([[[1., 3., 5.]], [[2., 4., 6.]]]), (1, c, 1)), tmin=-.3)


def test_finite_values_match_historical_rescale_and_independent_sample_sd():
    from ieeg.calc.scaling import rescale
    rng = np.random.default_rng(213)
    task = epochs(rng.normal(size=(21, 3, 7)), tmin=-.1)
    bsl = epochs(rng.normal(size=(12, 3, 4)), tmin=-.4)
    bsl_data = bsl.get_data().copy()
    historical = rescale(task.copy(), bsl.copy(), mode='zscore', copy=False)
    out, mask, qc = zscore_against_baseline(task, bsl, copy=True,
                                           outlier_removal=False, return_qc=True)
    assert_array_equal(out.get_data(), historical.get_data())
    expected = ((task.get_data() - bsl_data.mean(axis=(0, 2))[None, :, None]) /
                bsl_data.std(axis=(0, 2), ddof=1)[None, :, None])
    assert_allclose(out.get_data(), expected, rtol=0, atol=0)
    assert_array_equal(bsl.get_data(), bsl_data)
    assert not mask.any()
    assert qc['baseline']['ddof'] == 1
    assert qc['axes']['times_s'] != qc['baseline']['axes']['times_s']


def test_zero_mad_isolated_extreme_is_removed_and_flat_is_retained():
    data = np.zeros((20, 2, 4))
    data[-1, 0] = 1000.
    data[:, 1] = 7.
    source = epochs(data)
    out, qc = trial_level_outlier_removal(source, copy=True, return_qc=True)
    expected = np.zeros((20, 2), bool)
    expected[-1, 0] = True
    assert_array_equal(qc['new_outlier_mask'], expected)
    assert np.isnan(out.get_data()[-1, 0]).all()
    assert_array_equal(out.get_data()[:, 1], data[:, 1])
    assert_array_equal(source.get_data(), data)
    assert qc['outlier']['transient']['scaled_mad'] == [0., 0.]
    assert qc['outlier']['transient']['finite_trial_n'] == [20, 20]
    assert qc['reason_bits'][-1][0] == 8 | 16


def test_nonzero_mad_threshold_rule_unchanged():
    rng = np.random.default_rng(19)
    data = rng.normal(size=(30, 2, 8))
    data[-1, 0, 3] = 1000
    data[-2, 1] += 1000
    expected = np.zeros((30, 2), bool)
    for stat, threshold in [(np.max(np.abs(data), axis=2), 10.), (data.mean(axis=2), 8.)]:
        median = np.median(stat, axis=0)
        mad = np.median(np.abs(stat - median), axis=0) * 1.4826
        expected |= np.abs(stat - median) / mad > threshold
    out = trial_level_outlier_removal(epochs(data))
    assert_array_equal(np.isnan(out.get_data()).all(axis=2), expected)
    assert expected[-1, 0] and expected[-2, 1]


@pytest.mark.parametrize('bad, reason', [
    ([np.nan, np.nan, np.nan], 'insufficient_finite_samples'),
    ([np.nan, 2., np.nan], 'insufficient_finite_samples'),
    ([2., 2., 2.], 'zero_sd'),
    ([1., np.inf, 3.], 'nonfinite_mean'),
])
def test_invalid_baseline_yields_nan_reason_and_legacy_false_mask(bad, reason):
    bsl = epochs(np.array([[bad, [1., 2., 3.]]]))
    task = epochs(np.ones((4, 2, 5)))
    out, mask, qc = zscore_against_baseline(task, bsl, copy=True,
                                           outlier_removal=False, return_qc=True)
    assert np.isnan(out.get_data()[:, 0]).all()
    assert np.isfinite(out.get_data()[:, 1]).all()
    assert not mask.any()
    assert qc['baseline']['valid_channel'] == [False, True]
    assert reason in qc['baseline']['reason'][0]
    assert all(row[0] & 4 for row in qc['reason_bits'])
    assert not np.asarray(qc['new_outlier_mask']).any()
    json.dumps(qc, allow_nan=False)


def test_nan_baseline_omission_matches_historical_rescale():
    from ieeg.calc.scaling import rescale
    bsl = epochs([[1., np.nan, 3.], [5., 7., np.nan]])
    task = epochs([[2., 4.], [np.nan, 8.]])
    old = rescale(task.copy(), bsl.copy(), mode='zscore', copy=False)
    out, mask, qc = zscore_against_baseline(task, bsl, copy=True,
                                           outlier_removal=False, return_qc=True)
    assert_array_equal(out.get_data(), old.get_data())
    assert qc['baseline']['finite_n'] == [4]
    assert qc['support']['input_cell_finite_n'] == [[2], [1]]
    assert not mask.any()


@pytest.mark.parametrize('names', [['C1', 'C0'], ['C0', 'other']])
def test_same_shape_wrong_channel_identity_rejected_before_task_mutation(names):
    task = epochs(np.arange(24).reshape(3, 2, 4))
    before = task.get_data().copy()
    bsl = baseline(2)
    bsl.rename_channels(dict(zip(bsl.ch_names, names)))
    with pytest.raises(ValueError, match='channel names and order'):
        zscore_against_baseline(task, bsl, copy=False)
    assert_array_equal(task.get_data(), before)
    assert task.ch_names == ['C0', 'C1']


def test_data_picks_keep_bad_data_channels_and_report_original_mapping():
    from ieeg.calc.scaling import rescale
    task = epochs(np.arange(36).reshape(3, 3, 4), names=['C0', 'trigger', 'C1'],
                  kinds=['seeg', 'stim', 'seeg'])
    bsl = epochs(np.arange(18).reshape(2, 3, 3), names=['C0', 'ignored', 'C1'],
                 kinds=['seeg', 'stim', 'seeg'])
    task.info['bads'] = ['C1']
    bsl.info['bads'] = ['C1']
    expected = rescale(task.copy(), bsl.copy(), mode='zscore', copy=False)
    out, mask, qc = zscore_against_baseline(task, bsl, copy=False,
                                           outlier_removal=False, return_qc=True)
    assert out is task
    assert out.ch_names == ['C0', 'C1']
    assert_array_equal(out.get_data(), expected.get_data())
    assert qc['axes']['picked_channel_indices'] == [0, 2]
    assert qc['axes']['original_channel_names'] == ['C0', 'trigger', 'C1']
    assert qc['shape'] == [3, 2, 4]
    assert bsl.ch_names == ['C0', 'ignored', 'C1']
    assert mask.shape == (3, 2)


def test_outlier_window_masks_full_cell_but_ignores_outside_extreme():
    data = np.full((20, 1, 5), 2.)
    data[0, 0, 0] = 1000.
    data[1, 0, 3] = 1000.
    task = epochs(data)
    out, mask, qc = zscore_against_baseline(task, baseline(), copy=True,
                    outlier_window=(.2, .4), return_qc=True)
    assert not mask[0, 0] and mask[1, 0]
    assert np.isfinite(out.get_data()[0]).all()
    assert np.isnan(out.get_data()[1]).all()
    assert_array_equal(task.get_data(), data)
    assert qc['outlier']['time_indices'] == [2, 3, 4]
    assert qc['outlier']['requested_window_s'] == [.2, .4]
    assert np.asarray(qc['new_outlier_mask']).sum() == 1
    assert qc['support']['output_finite_n'] == [[19] * 5]


def test_missing_window_is_legacy_mask_without_being_new_outlier():
    data = np.full((20, 1, 5), 2.)
    data[0, 0, 2:] = np.nan
    out, mask, qc = zscore_against_baseline(epochs(data), baseline(),
                    outlier_window=(.2, .4), return_qc=True)
    assert mask[0, 0] and np.isnan(out.get_data()[0]).all()
    assert not np.asarray(qc['new_outlier_mask']).any()
    assert qc['reason_bits'][0][0] == 1 | 32
    assert qc['support']['input_cell_finite_n'][0] == [2]


def test_all_missing_cells_are_not_new_outliers_and_json_is_strict():
    task = epochs(np.full((3, 1, 4), np.nan))
    out, qc = trial_level_outlier_removal(task, return_qc=True)
    assert out is task
    assert not np.asarray(qc['new_outlier_mask']).any()
    assert qc['outlier']['transient']['median'] == [None]
    assert qc['outlier']['sustained']['scaled_mad'] == [None]
    assert qc['support']['output_finite_n'] == [[0, 0, 0, 0]]
    assert qc['legacy_return_mask'] is None
    json.dumps(qc, allow_nan=False)


def test_qc_is_deterministic_and_binds_values_support_and_axes():
    task = epochs([[2., 3., 4.], [3., 4., 5.]])
    def run(x):
        return zscore_against_baseline(x, baseline(), copy=True,
                                      outlier_removal=False, return_qc=True)[2]
    a, b = run(task), run(task)
    assert a == b
    changed = task.copy()
    changed.get_data(copy=False)[0, 0, 0] += 1.
    c = run(changed)
    assert a['fingerprints']['input_array_sha256'] != c['fingerprints']['input_array_sha256']
    assert a['fingerprints']['output_array_sha256'] != c['fingerprints']['output_array_sha256']
    assert a['fingerprints']['output_finite_support_sha256'] == c['fingerprints']['output_finite_support_sha256']
    changed.get_data(copy=False)[0, 0, 0] = np.nan
    d = run(changed)
    assert a['fingerprints']['output_finite_support_sha256'] != d['fingerprints']['output_finite_support_sha256']
    changed = task.copy().shift_time(.1)
    e = run(changed)
    assert a['fingerprints']['axes_sha256'] != e['fingerprints']['axes_sha256']
    changed = task.copy()
    changed.events[0, 0] += 1
    assert a['fingerprints']['axes_sha256'] != run(changed)['fingerprints']['axes_sha256']
    json.dumps(a, allow_nan=False)


def test_clean_baseline_policy_identity_and_legacy_return_arities():
    bsl = epochs([[1., 3.], [999., 999.], [3., 5.]],
                 annotations=['CORRECT', 'NOISY_BSL', 'RESP_ERR'])
    task = epochs([[2., 3.], [4., 5.]], annotations=['NOISY_BSL', 'CORRECT'])
    out, mask, qc = zscore_against_baseline(task, bsl, copy=True,
                                           outlier_removal=False, return_qc=True)
    assert len(out) == 2 and len(bsl) == 3
    assert qc['baseline']['keep_mask'] == [True, False, True]
    assert qc['baseline']['axes']['selection'] == [0, 2]
    assert qc['baseline']['retained_trial_n'] == 2
    assert qc['baseline']['mean'] == [3.]
    assert len(zscore_against_baseline(task, bsl, copy=True)) == 2
    assert trial_level_outlier_removal(task) is task
    missing = bsl.copy()
    missing.metadata = None
    with pytest.raises(ValueError, match='metadata'):
        zscore_against_baseline(task, missing)
    with pytest.raises(ValueError, match='No clean'):
        zscore_against_baseline(task, bsl[1:2])
