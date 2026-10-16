"""Historical support must not silently migrate to today's outlier policy."""
import json

import mne
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_array_equal

from lexical_pipeline.stats.hga import (
    PRESERVE_SUPPORT_POLICY, zscore_against_baseline, zscore_preserving_support,
)


def epochs(data, tmin=0.):
    data = np.asarray(data, dtype=float)
    n, c, _ = data.shape
    return mne.EpochsArray(data, mne.create_info([f'C{i}' for i in range(c)], 10., 'seeg'),
        tmin=tmin, verbose=False,
        metadata=pd.DataFrame({'resp_annotation': ['CORRECT'] * n}))


def sources():
    task = epochs(np.arange(120).reshape(20, 2, 3) / 10.)
    task._data[-1, 0] += 10000.
    baseline = epochs(np.arange(24).reshape(4, 2, 3), tmin=-.3)
    raw, _ = zscore_against_baseline(task, baseline, copy=True, outlier_removal=False)
    canonical = raw.copy()
    canonical._data[:] = raw.get_data().astype('float32')
    return task, baseline, canonical


def run(task, baseline, canonical):
    return zscore_preserving_support(task, baseline, canonical, canonical_sha256='a' * 64)


def test_preserves_historical_global_and_partial_support_without_new_mad_policy():
    task, baseline, canonical = sources()
    canonical._data[2] = np.nan
    canonical._data[3, 1, 1] = np.nan
    before = [x.get_data().copy() for x in (task, baseline, canonical)]
    _, ordinary_mask = zscore_against_baseline(task, baseline, copy=True)
    assert ordinary_mask[-1, 0]
    out, qc = run(task, baseline, canonical)
    assert_array_equal(out.get_data(), before[-1])
    assert np.isfinite(out.get_data()[-1, 0]).all()
    for x, expected in zip((task, baseline, canonical), before):
        assert_array_equal(x.get_data(), expected)
    assert qc['normalization_policy_version'] == PRESERVE_SUPPORT_POLICY
    assert not qc['raw_normalization']['outlier']['enabled']
    assert not qc['repairs']['ordinary_outlier_policy_applied']
    assert qc['canonical_support']['existing_support_preserved']
    assert qc['canonical_support']['restored_nan_sample_n'] == 0
    assert qc['canonical_support']['source_sha256'] == 'a' * 64
    assert qc['fingerprints']['input_array_sha256'] == qc['fingerprints']['output_array_sha256']
    json.dumps(qc, allow_nan=False)


def test_invalid_baseline_and_canonical_infinity_are_only_automatic_repairs():
    task, baseline, canonical = sources()
    baseline._data[:, 0] = 4.
    canonical._data[0, 1, 0] = np.inf
    canonical._data[1, 1, 1] = -np.inf
    canonical._data[2, 1, 2] = np.nan
    out, qc = run(task, baseline, canonical)
    assert np.isnan(out.get_data()[:, 0]).all()
    expected = canonical.get_data().copy()
    expected[:, 0] = np.nan
    expected[np.isinf(expected)] = np.nan
    assert_array_equal(out.get_data(), expected)
    assert qc['repairs']['invalid_baseline_channels'] == [True, False]
    assert qc['repairs']['canonical_inf_to_nan_n'] == 2
    assert qc['repairs']['newly_nan_from_invalid_baseline_n'] == 60
    assert qc['canonical_support']['nan_sample_n'] == 1
    json.dumps(qc, allow_nan=False)


def test_retained_mad0_deviation_requires_review_but_existing_exclusion_survives():
    task = epochs(np.zeros((20, 1, 3)))
    task._data[-1] = 1000.
    baseline = epochs(np.arange(6).reshape(2, 1, 3), tmin=-.3)
    raw, _ = zscore_against_baseline(task, baseline, copy=True, outlier_removal=False)
    canonical = raw.copy()
    canonical._data[:] = raw.get_data().astype('float32')
    with pytest.raises(ValueError, match='MAD0 deviation retained.*review'):
        run(task, baseline, canonical)
    canonical._data[-1] = np.nan
    out, qc = run(task, baseline, canonical)
    assert_array_equal(out.get_data(), canonical.get_data())
    assert qc['mad0_review_gate']['already_excluded_suspect_cell_n'] == 1
    task._data[-1] = 0.
    flat, _ = zscore_against_baseline(task, baseline, copy=True, outlier_removal=False)
    flat._data[:] = flat.get_data().astype('float32')
    assert np.isfinite(run(task, baseline, flat)[0].get_data()).all()


@pytest.mark.parametrize('field', ['values', 'events', 'selection', 'times', 'channel_names',
                                  'channel_types', 'bads', 'metadata', 'drop_log'])
def test_changed_values_or_epoch_identity_require_review(field):
    task, baseline, canonical = sources()
    if field == 'values': canonical._data[0, 0, 0] += 1.
    elif field == 'events': canonical.events[0, 0] += 1
    elif field == 'selection': canonical.selection[0] += 1
    elif field == 'times': canonical.shift_time(.1)
    elif field == 'channel_names': canonical.rename_channels({'C0': 'different'})
    elif field == 'channel_types': canonical.set_channel_types({'C0': 'ecog'})
    elif field == 'bads': canonical.info['bads'] = ['C0']
    elif field == 'metadata': canonical.metadata.loc[0, 'resp_annotation'] = 'NOISY_BSL'
    elif field == 'drop_log': canonical.drop_log = (('EXCLUDED',),) + canonical.drop_log[1:]
    with pytest.raises(ValueError, match='identity mismatch|finite normalized values differ'):
        run(task, baseline, canonical)


def test_new_input_missingness_cannot_be_labeled_an_allowed_repair():
    task, baseline, canonical = sources()
    task._data[0, 1, 0] = np.nan
    with pytest.raises(ValueError, match='New nonfinite.*requires review'):
        run(task, baseline, canonical)
    canonical._data[0, 1, 0] = np.nan
    assert np.isnan(run(task, baseline, canonical)[0]._data[0, 1, 0])


def test_single_precision_comparison_cannot_hide_float32_overflow():
    task, baseline, canonical = sources()
    task._data[0, 1, 0] = 1e100
    canonical._data[0, 1, 0] = 2e100
    with pytest.raises(ValueError, match='finite normalized values differ'):
        run(task, baseline, canonical)
