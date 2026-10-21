"""High-gamma-activity statistics helpers (dataset-agnostic).

Reusable machinery shared by the per-dataset HGA drivers (time_perm_bands and the
diff_* contrast scripts): trial-level outlier removal, and the window-restricted
permutation-cluster + embed/grow-extent routine that those scripts used to
duplicate inline.
"""
import hashlib
import json
import logging
import warnings

import numpy as np
from ieeg.calc.stats import time_perm_cluster


# Median-absolute-deviation scale factor: MAD * MAD_TO_SIGMA estimates the
# standard deviation of a normal distribution, so the thresholds below read in
# familiar "sigma" units while staying robust to the very outliers we remove.
MAD_TO_SIGMA = 1.4826


QC_VERSION = "hga_qc_v1"
_QC_REASONS = {
    "input_nonfinite": 1,
    "input_no_finite_support": 2,
    "invalid_baseline": 4,
    "transient_outlier": 8,
    "sustained_outlier": 16,
    "detection_window_all_nan": 32,
}


def _json_values(value):
    """Convert numerical diagnostics to strict JSON (undefined numbers = null)."""
    if isinstance(value, np.ndarray):
        return _json_values(value.tolist())
    if isinstance(value, np.generic):
        return _json_values(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): _json_values(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_values(v) for v in value]
    return value


def _array_sha256(data):
    """Versioned, shape/dtype-aware little-endian bytes; canonical NaN payloads."""
    data = np.array(data, dtype=data.dtype.newbyteorder('<'), order='C', copy=True)
    if np.issubdtype(data.dtype, np.floating):
        data[np.isnan(data)] = np.nan
    header = json.dumps({'version': 1, 'shape': list(data.shape),
                         'dtype': data.dtype.str}, sort_keys=True).encode()
    return hashlib.sha256(header + b'\0' + data.tobytes()).hexdigest()


def _epoch_axes(epochs, original_names=None):
    names = list(epochs.ch_names)
    original_names = names if original_names is None else original_names
    return _json_values({
        'channel_names': names, 'original_channel_names': original_names,
        'picked_channel_indices': [original_names.index(n) for n in names],
        'times_s': epochs.times, 'selection': epochs.selection,
        'events': epochs.events, 'event_id': epochs.event_id,
    })


def _axes_sha256(axes):
    return hashlib.sha256(json.dumps(axes, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def _input_qc(data):
    finite = np.isfinite(data)
    counts = finite.sum(axis=2)
    reasons = np.zeros(data.shape[:2], dtype=np.uint8)
    reasons[counts < data.shape[2]] |= _QC_REASONS['input_nonfinite']
    reasons[counts == 0] |= _QC_REASONS['input_no_finite_support']
    return counts, reasons, _array_sha256(data)


def _finish_qc(epochs, input_qc, *, original_names, outlier, baseline=None,
               legacy_mask=None, invalid_baseline=None):
    data = epochs.get_data(copy=False)
    counts, reasons, input_sha = input_qc
    if invalid_baseline is not None:
        reasons[:, invalid_baseline] |= _QC_REASONS['invalid_baseline']
    reasons[outlier['transient_mask']] |= _QC_REASONS['transient_outlier']
    reasons[outlier['sustained_mask']] |= _QC_REASONS['sustained_outlier']
    reasons[outlier['window_all_nan_mask']] |= _QC_REASONS['detection_window_all_nan']
    axes = _epoch_axes(epochs, original_names)
    finite = np.isfinite(data)
    return _json_values({
        'qc_version': QC_VERSION,
        'operation': ('zscore_against_baseline' if baseline is not None
                      else 'trial_level_outlier_removal'),
        'algorithm_version': 'pooled_ddof1_mad_zero_deviation_v1',
        'shape': data.shape, 'axes': axes,
        'fingerprints': {'input_array_sha256': input_sha,
                         'output_array_sha256': _array_sha256(data),
                         'axes_sha256': _axes_sha256(axes),
                         'output_finite_support_sha256': _array_sha256(finite)},
        'support': {'input_cell_finite_n': counts,
                    'output_cell_finite_n': finite.sum(axis=2),
                    'output_finite_n': finite.sum(axis=0)},
        'new_outlier_mask': outlier['transient_mask'] | outlier['sustained_mask'],
        'legacy_return_mask': legacy_mask, 'reason_bits': reasons,
        'reason_definitions': _QC_REASONS, 'outlier': outlier,
        'baseline': baseline,
    })


def _outlier_decisions(data, thresh, sustained_thresh):
    """One detector for standalone, full-epoch and cropped normalization paths."""
    def robust(stat, threshold):
        median = np.nanmedian(stat, axis=0)
        deviation = np.abs(stat - median)
        mad = np.nanmedian(deviation, axis=0) * MAD_TO_SIGMA
        with np.errstate(divide='ignore', invalid='ignore'):
            z = deviation / mad
        # A zero spread only excuses values exactly at the median. An isolated
        # deviation is still an outlier; a genuinely flat channel flags nothing.
        z = np.where((mad == 0) & (deviation == 0), 0., z)
        return z > threshold, {'median': median, 'scaled_mad': mad,
                               'finite_trial_n': np.isfinite(stat).sum(axis=0)}

    # Empty cells are retained as missing support, never imputed. Suppress only
    # the expected NumPy empty-slice diagnostic; the QC records those cells.
    with warnings.catch_warnings(), np.errstate(invalid='ignore'):
        warnings.filterwarnings('ignore', message='All-NaN slice encountered', category=RuntimeWarning)
        warnings.filterwarnings('ignore', message='Mean of empty slice', category=RuntimeWarning)
        transient, transient_stats = robust(np.nanmax(np.abs(data), axis=2), thresh)
        sustained, sustained_stats = robust(np.nanmean(data, axis=2), sustained_thresh)
    return {'enabled': True, 'thresh': thresh, 'sustained_thresh': sustained_thresh,
            'mad_scale': MAD_TO_SIGMA, 'requested_window_s': None,
            'time_indices': np.arange(data.shape[2]),
            'transient_mask': transient, 'sustained_mask': sustained,
            'window_all_nan_mask': np.isnan(data).all(axis=2),
            'transient': transient_stats, 'sustained': sustained_stats}


def trial_level_outlier_removal(epochs, thresh=10.0, sustained_thresh=8.0,
                                copy=False, *, return_qc=False):
    """Set whole trial/channel cells to NaN using max-abs and mean robust z.

    Each statistic is compared across trials separately per channel using
    ``abs(stat - median) / (1.4826 * MAD)``. With zero MAD, exact median values
    have robust z=0 and nonzero deviations have robust z=infinity. True flat
    channels therefore survive while isolated extremes are removed.

    The default return is the cleaned Epochs, modified in place unless copy=True.
    With return_qc=True, return ``(epochs, qc)``; qc is strict JSON-compatible
    provenance including input/output support, reasons and identities. See
    ``docs/hga_qc.md``. No trials or channels are dropped by this function.
    """
    if copy:
        epochs = epochs.copy()
    data = epochs.get_data(copy=False)
    before = _input_qc(data) if return_qc else None
    outlier = _outlier_decisions(data, thresh, sustained_thresh)
    bad = outlier['transient_mask'] | outlier['sustained_mask']
    if bad.any():
        logging.info('Robust per-channel outliers: NaN %d/%d trial-channel cells',
                     int(bad.sum()), bad.size)
        data[bad] = np.nan
    if return_qc:
        return epochs, _finish_qc(epochs, before, original_names=epochs.ch_names,
                                  outlier=outlier)
    return epochs


def windowed_cluster_with_extent(
    win_act, win_bsl, full_act, full_bsl,
    n_channels, n_times, w0,
    p_thresh=0.1, n_perm=5000, tails=1, ignore_adjacency=1, n_jobs=-1,
    null_callback=None,
):
    """Window-restricted permutation cluster test, embedded + grown to full extent.

    The significance decision is made by a permutation cluster test over the
    window only (``win_act`` vs ``win_bsl``), so the cluster-size null is built
    from exactly that window. The resulting window mask/pvals are embedded onto
    the full epoch time axis at ``[w0 : w0 + win_len]``. Then, only if a cluster
    reaches a window edge, the mask is grown out of the window through contiguous
    cluster-forming-threshold samples of a full-epoch permutation
    (``full_act`` vs ``full_bsl``) -- restoring the full temporal extent without
    changing which channels/clusters are significant.

    This is the routine time_perm_bands and the diff_* drivers used to duplicate
    inline; callers pass their own act/bsl arrays and ``tails`` and compute
    ``sig_ch_names`` from the returned window arrays.

    Parameters
    ----------
    win_act, win_bsl : np.ndarray
        Trial arrays for the windowed significance test (act vs bsl).
    full_act, full_bsl : np.ndarray
        Trial arrays for the full-epoch extent-growing test.
    n_channels, n_times : int
        Shape of the full epoch time axis to embed onto.
    w0 : int
        Index of the window's first sample on the full axis.
    p_thresh : float
        Cluster-forming threshold (also the pointwise suprathreshold for growth).
    tails : int
        1 (greater), -1 (less), or 2 (two-sided).
    null_callback : callable, optional
        Called as ``callback(stage, channel, record)`` from worker threads.
        Retains upstream cluster-null draws and statistic summaries without
        changing inference. Stages are ``window`` and optional ``full_extent``.

    Returns
    -------
    mask, pvals : np.ndarray, shape (n_channels, n_times)
        Full-axis significance mask and p-values.
    mask_w, pvals_w : np.ndarray
        The window-only mask/pvals (for the caller's sig-channel selection).
    """
    def cluster_test(stage, act, bsl, **kwargs):
        if null_callback is None:
            return time_perm_cluster(act, bsl, **kwargs)
        from .permutation_audit import time_perm_cluster_audited
        return time_perm_cluster_audited(
            act, bsl, audit_callback=lambda ch, record: null_callback(stage, ch, record),
            **kwargs)

    mask_w, pvals_w = cluster_test('window', win_act, win_bsl,
                                        p_thresh=p_thresh,
                                        ignore_adjacency=ignore_adjacency,
                                        n_perm=n_perm, n_jobs=n_jobs,
                                        tails=tails)

    # Embed the window mask/pvals back onto the full epoch time axis.
    mask = np.zeros((n_channels, n_times), dtype=mask_w.dtype)
    pvals = np.ones((n_channels, n_times), dtype=pvals_w.dtype)
    w1 = w0 + mask_w.shape[1]  # one past the window's last sample
    mask[:, w0:w1] = mask_w
    pvals[:, w0:w1] = pvals_w

    # --- Extent: grow the saved mask out of the window in BOTH directions
    #     through contiguous cluster-forming-threshold samples over the full
    #     epoch. Skipped unless a cluster actually reaches a window edge. ---
    if mask[:, w0].any() or mask[:, w1 - 1].any():
        _, pvals_full = cluster_test('full_extent', full_act, full_bsl,
                                          p_thresh=p_thresh,
                                          ignore_adjacency=ignore_adjacency,
                                          n_perm=n_perm, n_jobs=n_jobs,
                                          tails=tails)
        supra = pvals_full < p_thresh  # pointwise suprathreshold, full-axis aligned
        for ch in np.flatnonzero(mask[:, w0:w1].any(axis=1)):
            # grow left from the window's leading edge
            if mask[ch, w0]:
                i = w0 - 1
                while i >= 0 and supra[ch, i]:
                    mask[ch, i] = True
                    pvals[ch, i] = pvals_full[ch, i]
                    i -= 1
            # grow right from the window's trailing edge
            if mask[ch, w1 - 1]:
                i = w1
                while i < supra.shape[1] and supra[ch, i]:
                    mask[ch, i] = True
                    pvals[ch, i] = pvals_full[ch, i]
                    i += 1

    return mask, pvals, mask_w, pvals_w


def zscore_against_baseline(task_epochs, baseline_epochs, *,
                            outlier_removal=True, outlier_window=None,
                            thresh=10.0, sustained_thresh=8.0, copy=False,
                            return_qc=False, error_tags=None):
    """Normalize against clean pre-Cue power and optionally remove outlier cells.

    The historical IEEG rescale operation is retained: pool baseline trials and
    time per data channel, omit NaNs, and use sample SD (ddof=1). Baseline and
    task have independent time axes. NOISY_BSL excludes baseline references
    only; task trials remain intact. After the existing data-channel picks,
    channel names/order must match. Invalid baseline channels (fewer than two
    finite samples, nonfinite mean/SD or zero SD) yield NaN, without a scale floor.

    Outlier statistics use the full epoch or the MNE-inclusive outlier_window;
    detected cells are masked across the entire output epoch. The legacy mask
    includes all-NaN detection cells and is always false if removal is disabled.
    With return_qc=True, return ``(epochs, legacy_mask, qc)`` instead of the
    historical pair. qc distinguishes new outliers from prior missingness and
    invalid baseline support. See ``docs/hga_qc.md`` for its versioned contract.
    The baseline input is never mutated. copy=True also protects the task input.
    """
    from ieeg.calc.scaling import dist, rescale
    # Match MNE Epochs.pick('data') exactly without copying the entire task just
    # to inspect names. This is the same resolver called by the installed pick.
    from mne.channels.channels import _picks_to_idx
    from lexical_pipeline.behavior import (NOISY_BASELINE_POLICY,
                                           clean_baseline_epochs,
                                           clean_baseline_mask)

    baseline_policy = {} if error_tags is None else {'error_tags': error_tags}
    original_baseline = baseline_epochs
    baseline_epochs = clean_baseline_epochs(baseline_epochs, **baseline_policy).copy().pick('data')
    picks = _picks_to_idx(task_epochs.info, 'data', 'all', (), allow_empty=False)
    names = [task_epochs.ch_names[i] for i in picks]
    if names != baseline_epochs.ch_names:
        raise ValueError('Task/baseline data channel names and order must match: '
                         f'{names!r} != {baseline_epochs.ch_names!r}')
    original_names = list(task_epochs.ch_names)
    before = (_input_qc(task_epochs.get_data(copy=False)[:, picks, :])
              if return_qc else None)
    basedata = baseline_epochs.get_data(copy=False)
    finite_n = np.isfinite(basedata).sum(axis=(0, 2))
    with warnings.catch_warnings(), np.errstate(divide='ignore', invalid='ignore'):
        warnings.filterwarnings('ignore', message='Mean of empty slice', category=RuntimeWarning)
        warnings.filterwarnings('ignore', message='Degrees of freedom <= 0', category=RuntimeWarning)
        mean, sd = dist(basedata, axis=(0, 2), mode='std', ddof=1, keepdims=True)
    mean, sd = mean.reshape(-1), sd.reshape(-1)
    valid = (finite_n >= 2) & np.isfinite(mean) & np.isfinite(sd) & (sd > 0)
    baseline_qc = None
    if return_qc:
        original_data = original_baseline.get_data(copy=False)
        original_axes = _epoch_axes(original_baseline)
        used_axes = _epoch_axes(baseline_epochs, original_baseline.ch_names)
        reasons = [[reason for reason, failed in (
            ('insufficient_finite_samples', finite_n[i] < 2),
            ('nonfinite_mean', not np.isfinite(mean[i])),
            ('nonfinite_sd', not np.isfinite(sd[i])), ('zero_sd', sd[i] == 0))
            if failed] for i in range(len(names))]
        baseline_qc = {
            'policy_version': NOISY_BASELINE_POLICY,
            'original_trial_n': len(original_baseline),
            'retained_trial_n': len(baseline_epochs),
            'keep_mask': clean_baseline_mask(original_baseline.metadata['resp_annotation'], **baseline_policy),
            'axes': used_axes, 'original_axes': original_axes,
            'ddof': 1, 'reduce_axes': [0, 2], 'mean': mean, 'sd': sd,
            'finite_n': finite_n, 'valid_channel': valid, 'reason': reasons,
            'fingerprints': {
                'original_array_sha256': _array_sha256(original_data),
                'original_axes_sha256': _axes_sha256(original_axes),
                'original_finite_support_sha256': _array_sha256(np.isfinite(original_data)),
                'used_array_sha256': _array_sha256(basedata),
                'used_axes_sha256': _axes_sha256(used_axes),
                'used_finite_support_sha256': _array_sha256(np.isfinite(basedata))}}
    if copy:
        task_epochs = task_epochs.copy()
    with warnings.catch_warnings(), np.errstate(divide='ignore', invalid='ignore'):
        warnings.filterwarnings('ignore', message='Mean of empty slice', category=RuntimeWarning)
        warnings.filterwarnings('ignore', message='Degrees of freedom <= 0', category=RuntimeWarning)
        rescale(task_epochs, baseline_epochs, mode='zscore', copy=False)
    data = task_epochs.get_data(copy=False)
    data[:, ~valid, :] = np.nan
    mask = np.zeros(data.shape[:2], dtype=bool)
    outlier = {'enabled': False, 'thresh': thresh, 'sustained_thresh': sustained_thresh,
               'mad_scale': MAD_TO_SIGMA, 'requested_window_s': outlier_window,
               'time_indices': [], 'transient_mask': mask.copy(),
               'sustained_mask': mask.copy(), 'window_all_nan_mask': mask.copy(),
               'transient': None, 'sustained': None}
    if outlier_removal:
        probe = (task_epochs if outlier_window is None else task_epochs.copy().crop(
            tmin=outlier_window[0], tmax=outlier_window[1]))
        outlier = _outlier_decisions(probe.get_data(copy=False), thresh, sustained_thresh)
        outlier['requested_window_s'] = outlier_window
        outlier['time_indices'] = np.searchsorted(task_epochs.times, probe.times)
        mask = (outlier['transient_mask'] | outlier['sustained_mask'] |
                outlier['window_all_nan_mask'])
        data[mask] = np.nan
    if return_qc:
        return task_epochs, mask, _finish_qc(
            task_epochs, before, original_names=original_names, outlier=outlier,
            baseline=baseline_qc, legacy_mask=mask, invalid_baseline=~valid)
    return task_epochs, mask


PRESERVE_SUPPORT_POLICY = 'hga-normalization-preserve-support-v1'


def zscore_preserving_support(task_epochs, baseline_epochs, canonical_epochs, *,
                              canonical_sha256, error_tags=None):
    """Validate normalization and repair pathology without changing old policy.

    Return ``(candidate, qc)``; all three inputs are protected. The candidate
    retains canonical values and missing support. Only an invalid baseline
    channel or a canonical infinity becomes newly NaN. Common finite values
    must agree exactly at the historical float32 serialization boundary.

    Ordinary MAD thresholds are never applied. A label-blind, zero-MAD/nonzero
    deviation still present in canonical support requires review and raises
    ValueError; historical outlier policy cannot be inferred from missingness.
    The caller supplies the verified canonical file SHA256 for provenance.
    """
    if (not isinstance(canonical_sha256, str) or len(canonical_sha256) != 64 or
            any(c not in '0123456789abcdef' for c in canonical_sha256)):
        raise ValueError('A verified lowercase canonical SHA256 is required')
    raw, _, raw_qc = zscore_against_baseline(
        task_epochs, baseline_epochs, copy=True, outlier_removal=False,
        return_qc=True, error_tags=error_tags)
    candidate = canonical_epochs.copy().pick('data')
    a, b = raw.get_data(copy=False), candidate.get_data(copy=False)
    metadata_equal = (raw.metadata is None and candidate.metadata is None) or (
        raw.metadata is not None and candidate.metadata is not None and
        raw.metadata.equals(candidate.metadata))
    identity = dict(
        shape=a.shape == b.shape, channel_names=raw.ch_names == candidate.ch_names,
        channel_types=raw.get_channel_types() == candidate.get_channel_types(),
        bad_channels=raw.info['bads'] == candidate.info['bads'],
        times=np.array_equal(raw.times, candidate.times),
        events=np.array_equal(raw.events, candidate.events),
        selection=np.array_equal(raw.selection, candidate.selection),
        event_id=raw.event_id == candidate.event_id,
        drop_log=raw.drop_log == candidate.drop_log, metadata=bool(metadata_equal))
    if not all(identity.values()):
        raise ValueError('Task/canonical epoch identity mismatch: ' +
                         ', '.join(k for k, valid in identity.items() if not valid))

    canonical_finite = np.isfinite(b)
    canonical_nan = np.isnan(b)
    canonical_inf = np.isinf(b)
    invalid_baseline = ~np.asarray(raw_qc['baseline']['valid_channel'], dtype=bool)
    if np.any(~np.isfinite(a) & canonical_finite & ~invalid_baseline[None, :, None]):
        raise ValueError('New nonfinite task normalization outside invalid baseline requires review')
    common = np.isfinite(a) & canonical_finite
    with np.errstate(over='ignore', invalid='ignore'):
        left, right = a[common].astype(np.float32), b[common].astype(np.float32)
    if (not np.isfinite(left).all() or not np.isfinite(right).all() or
            not np.array_equal(left, right)):
        raise ValueError('Common finite normalized values differ from canonical float32 values')

    # This gate is independent of condition labels and ordinary 10/8 thresholds.
    # It identifies a possible degenerate-spread artifact, not its historical
    # policy or a proven bug in the canonical producer.
    mad0 = {}
    suspect = np.zeros(a.shape[:2], dtype=bool)
    with warnings.catch_warnings(), np.errstate(invalid='ignore'):
        warnings.filterwarnings('ignore', message='All-NaN slice encountered', category=RuntimeWarning)
        warnings.filterwarnings('ignore', message='Mean of empty slice', category=RuntimeWarning)
        statistics = {'transient': np.nanmax(np.abs(a), axis=2),
                      'sustained': np.nanmean(a, axis=2)}
        for name, stat in statistics.items():
            median = np.nanmedian(stat, axis=0)
            deviation = np.abs(stat - median)
            mad = np.nanmedian(deviation, axis=0)
            flagged = (mad == 0) & (deviation > 0)
            suspect |= flagged
            mad0[name] = dict(median=median, mad=mad,
                             zero_mad_deviation_mask=flagged)
    retained_suspect = suspect & canonical_finite.any(axis=2)
    if retained_suspect.any():
        locations = np.argwhere(retained_suspect).tolist()
        raise ValueError('MAD0 deviation retained by canonical requires historical-policy review: '
                         f'{len(locations)} trial/channel cells; first indices {locations[:10]}')

    canonical_array_sha = _array_sha256(b)
    canonical_support_sha = _array_sha256(canonical_finite)
    b[canonical_inf] = np.nan
    b[:, invalid_baseline, :] = np.nan
    output_finite = np.isfinite(b)
    axes = _epoch_axes(candidate, canonical_epochs.ch_names)
    qc = dict(qc_version=QC_VERSION, operation='zscore_preserving_support',
        normalization_policy_version=PRESERVE_SUPPORT_POLICY,
        shape=b.shape, axes=axes, identity_checks=identity,
        raw_normalization=raw_qc,
        canonical_support=dict(source_sha256=canonical_sha256,
            array_sha256=canonical_array_sha, finite_support_sha256=canonical_support_sha,
            finite_cell_n=canonical_finite.sum(axis=2),
            nan_sample_n=int(canonical_nan.sum()), inf_sample_n=int(canonical_inf.sum()),
            historical_reason='Existing canonical support; historical exclusion rule is not inferred',
            existing_support_preserved=True, restored_nan_sample_n=0),
        repairs=dict(invalid_baseline_channels=invalid_baseline,
            canonical_inf_indices=np.argwhere(canonical_inf),
            newly_nan_from_invalid_baseline_n=int((canonical_finite & invalid_baseline[None, :, None]).sum()),
            canonical_inf_to_nan_n=int(canonical_inf.sum()),
            ordinary_outlier_policy_applied=False),
        mad0_review_gate=dict(status='PASS', action='review_only_no_mask_application',
            statistics=mad0, retained_suspect_cell_n=0,
            already_excluded_suspect_cell_n=int((suspect & ~canonical_finite.any(axis=2)).sum())),
        support=dict(input_cell_finite_n=canonical_finite.sum(axis=2),
            output_cell_finite_n=output_finite.sum(axis=2),
            output_finite_n=output_finite.sum(axis=0)),
        fingerprints=dict(input_array_sha256=canonical_array_sha,
            output_array_sha256=_array_sha256(b), axes_sha256=_axes_sha256(axes),
            output_finite_support_sha256=_array_sha256(output_finite)))
    return candidate, _json_values(qc)
