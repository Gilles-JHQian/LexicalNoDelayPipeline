"""Timing readout of a time series: duration, width, decay, peak (dataset-agnostic).

Existing readout code in this package reports where a response *peaks*
(``rerp.readout._latency_metrics`` gives peak amplitude, peak latency, a rising
50%-of-peak latency and an area) but never how long it *lasts*: there is no
falling edge, no width, no duration. Several modules grow contiguous
suprathreshold runs internally (``decoding.decoder``, ``rerp.sig``,
``rerp.group``) but all of them convert those runs straight into cluster mass and
none exposes the run itself.

This module fills that gap. Everything is vectorized over arbitrary leading axes
-- pass ``(n_trials, n_times)`` or ``(n_trials, k, n_times)`` and get results
shaped like the leading axes.

Two design points that matter for single-trial use:

* **A threshold defined as a fraction of the signal's own peak is not the same
  measurement as a threshold in absolute units**, and only the former is
  comparable across channels, subjects and projection methods whose scales
  differ. Both are offered; ``mode='fraction'`` is the one that travels.
* **Censoring is reported, not hidden.** A run still above threshold at the edge
  of the search window has a duration that is a lower bound, not a measurement,
  and downstream regressions have to know which trials those are.
"""
import logging

import numpy as np
from scipy.ndimage import gaussian_filter1d

logger = logging.getLogger(__name__)

# MAD -> sigma for a normal distribution, matching stats.hga.MAD_TO_SIGMA.
MAD_TO_SIGMA = 1.4826


def _as_rows(y):
    """Flatten every axis but the last into one row axis."""
    arr = np.asarray(y, dtype=float)
    if arr.ndim < 1:
        raise ValueError("y must have at least one axis")
    lead = arr.shape[:-1]
    return arr.reshape(-1, arr.shape[-1]), lead


def _window_slice(times, window):
    """Index slice of *times* inside *window* (inclusive), or the whole axis."""
    times = np.asarray(times, dtype=float)
    if window is None:
        return slice(None), times
    lo, hi = window
    idx = np.flatnonzero((times >= lo) & (times <= hi))
    if idx.size == 0:
        raise ValueError(f"window {window} selects no samples from the time axis")
    sl = slice(int(idx[0]), int(idx[-1]) + 1)
    return sl, times[sl]


def smooth_gaussian(y, fs, sigma_s, *, axis=-1, mode='nearest'):
    """Gaussian-smooth along *axis* with a kernel given in seconds.

    Smooth the whole trace, not just the analysis window: smoothing a
    pre-cropped segment truncates the kernel at the crop boundary and biases the
    first and last ``~3 sigma`` of the segment -- which is exactly where an
    onset-locked response lives.

    Parameters
    ----------
    y : array_like
    fs : float
        Sampling rate, Hz.
    sigma_s : float
        Kernel standard deviation in seconds. FWHM is ``2.355 * sigma_s``.
    """
    sigma_samples = float(sigma_s) * float(fs)
    if sigma_samples <= 0:
        return np.asarray(y, dtype=float).copy()
    return gaussian_filter1d(np.asarray(y, dtype=float), sigma_samples,
                             axis=axis, mode=mode)


def contiguous_runs(mask, *, min_len=1):
    """Locate contiguous True runs along the last axis.

    Parameters
    ----------
    mask : array_like of bool, shape (..., n_times)
    min_len : int
        Runs shorter than this are dropped.

    Returns
    -------
    dict
        ``row`` : (n_runs,) flattened leading index of each surviving run.
        ``start`` : (n_runs,) first sample index (inclusive).
        ``stop`` : (n_runs,) last sample index (inclusive).
        ``length`` : (n_runs,) number of samples.
        ``run_at`` : (n_rows, n_times) int, index into the above arrays for each
        sample, ``-1`` where no surviving run covers that sample.
        ``lead_shape`` : the leading shape that was flattened.
    """
    arr, lead = _as_rows(np.asarray(mask, dtype=bool))
    n_rows, n_times = arr.shape
    padded = np.zeros((n_rows, n_times + 2), dtype=np.int8)
    padded[:, 1:-1] = arr
    d = np.diff(padded, axis=1)                       # (n_rows, n_times + 1)
    start_row, start_col = np.nonzero(d == 1)
    _, end_col = np.nonzero(d == -1)
    length = end_col - start_col
    keep = length >= int(min_len)
    # Global run index per sample, before filtering: cumsum of run starts within
    # each row, offset by the number of runs in the preceding rows.
    run_no = np.cumsum(d == 1, axis=1)[:, :n_times]
    runs_per_row = np.bincount(start_row, minlength=n_rows)
    row_offset = np.concatenate([[0], np.cumsum(runs_per_row)[:-1]])
    run_at = np.where(arr, row_offset[:, None] + run_no - 1, -1)
    # Renumber to the surviving runs only.
    remap = np.full(length.size + 1, -1, dtype=np.int64)
    remap[np.flatnonzero(keep)] = np.arange(int(keep.sum()))
    run_at = np.where(run_at >= 0, remap[run_at], -1)
    return {'row': start_row[keep], 'start': start_col[keep],
            'stop': end_col[keep] - 1, 'length': length[keep],
            'run_at': run_at, 'lead_shape': lead}


def peak_metrics(y, times, *, window=None, peak_stat='p95', baseline=None):
    """Peak amplitude, peak latency and fractional-area latency.

    Parameters
    ----------
    y : array_like, shape (..., n_times)
    times : array_like, shape (n_times,)
    window : (float, float), optional
        Restrict the search. Default: the whole axis.
    peak_stat : {'p95', 'max'} or float
        Statistic used for the peak *amplitude*. ``'max'`` over a long window is
        upward-biased and its location is unstable; a high percentile is a more
        reliable plateau level. A float is taken as the percentile. The
        *latency* always comes from the argmax, which is where the peak is.
    baseline : array_like, shape (...), optional
        Reference level subtracted before the area is accumulated. Default 0.

    Returns
    -------
    dict with (...) shaped arrays
        ``peak_amplitude``, ``peak_amplitude_max``, ``peak_latency``,
        ``area_latency`` (time at which the rectified cumulative area reaches
        half its total -- stable where the argmax is not).
    """
    arr, lead = _as_rows(y)
    sl, t_win = _window_slice(times, window)
    seg = arr[:, sl]
    if peak_stat == 'max':
        pct = None
    elif peak_stat == 'p95':
        pct = 95.0
    else:
        pct = float(peak_stat)
    with np.errstate(invalid='ignore'):
        amp_max = np.nanmax(seg, axis=1)
        amp = amp_max if pct is None else np.nanpercentile(seg, pct, axis=1)
        lat = t_win[np.nanargmax(np.where(np.isnan(seg), -np.inf, seg), axis=1)]
    allnan = np.isnan(seg).all(axis=1)
    amp = np.where(allnan, np.nan, amp)
    amp_max = np.where(allnan, np.nan, amp_max)
    lat = np.where(allnan, np.nan, lat)

    base = np.zeros(arr.shape[0]) if baseline is None else \
        np.asarray(baseline, dtype=float).reshape(-1)
    rect = np.clip(seg - base[:, None], 0.0, None)
    rect = np.where(np.isnan(rect), 0.0, rect)
    csum = np.cumsum(rect, axis=1)
    total = csum[:, -1]
    with np.errstate(invalid='ignore', divide='ignore'):
        frac = csum / total[:, None]
    hit = np.argmax(frac >= 0.5, axis=1)
    area_lat = np.where(total > 0, t_win[hit], np.nan)
    area_lat = np.where(allnan, np.nan, area_lat)

    return {k: v.reshape(lead) for k, v in
            {'peak_amplitude': amp, 'peak_amplitude_max': amp_max,
             'peak_latency': lat, 'area_latency': area_lat}.items()}


def reference_level(y, times, *, window, robust_sd=True):
    """Level (and robust scale) of a pre-response reference segment.

    Deliberately not called a "baseline": in an epoch locked to a mid-trial
    landmark the pre-landmark segment is usually still task-driven, and calling
    it a baseline invites the reader to assume a rest period that is not there.

    The scale is estimated from successive differences rather than from the raw
    spread, so a slow drift or a task-driven DC level in the reference segment
    does not inflate it.

    Returns
    -------
    dict with (...) shaped arrays: ``level``, ``sd``.
    """
    arr, lead = _as_rows(y)
    sl, _ = _window_slice(times, window)
    seg = arr[:, sl]
    level = np.nanmedian(seg, axis=1)
    if robust_sd:
        diffs = np.abs(np.diff(seg, axis=1))
        mad = np.nanmedian(diffs, axis=1)
        sd = mad * MAD_TO_SIGMA / np.sqrt(2.0)
    else:
        sd = np.nanstd(seg, axis=1)
    return {'level': level.reshape(lead), 'sd': sd.reshape(lead)}


def threshold_duration(y, times, fs, *, window=None, reference_window=None,
                       reference=None, reference_sd=None,
                       mode='fraction', fraction=0.5, threshold=None,
                       n_sd=2.0, peak_stat='p95', min_len_s=0.05,
                       pick='peak'):
    """Duration of the suprathreshold segment, with censoring reported.

    Parameters
    ----------
    y : array_like, shape (..., n_times)
    times : array_like, shape (n_times,)
    fs : float
        Sampling rate, Hz.
    window : (float, float), optional
        Search window. Runs are found only inside it.
    reference_window : (float, float), optional
        Segment used for the reference level (and, in ``'sd'`` mode, the scale).
        Required unless *mode* is ``'absolute'`` with an explicit *threshold*, or
        *reference* is supplied.
    reference : array_like, shape (...), optional
        Reference level supplied from **outside** this epoch, overriding
        *reference_window*. Use this whenever the pre-landmark segment of the
        analysed epoch is not a resting period -- e.g. an epoch locked to a
        mid-trial landmark, where the samples before the landmark are still
        task-driven and a within-epoch reference is contaminated by the very
        response being measured. A separately recorded baseline epoch gives an
        uncontaminated level on the same scale.
    reference_sd : array_like, shape (...), optional
        Scale supplied from outside, overriding the within-epoch estimate in
        ``mode='sd'``. Same reasoning: a scale measured on a contaminated
        segment is not the signal's noise level.
    mode : {'fraction', 'sd', 'absolute'}
        ``'fraction'`` -- ``theta = ref + fraction * (peak - ref)``. Scale-free,
        so it is comparable across signals whose units differ, and it makes
        duration something other than a restatement of amplitude.
        ``'sd'`` -- ``theta = ref + n_sd * sd``. Invalid for signals with a hard
        floor (an NNLS trace clamped to exactly zero on a large share of samples
        has a collapsed ``sd`` and an absurd peak-to-sd ratio); the caller is
        responsible for not using it there.
        ``'absolute'`` -- ``theta = threshold``.
    fraction, threshold, n_sd : float
        Parameters of the respective modes.
    peak_stat : {'p95', 'max'} or float
        Peak statistic feeding ``'fraction'`` mode.
    min_len_s : float
        Minimum contiguous suprathreshold duration, seconds. Shorter runs are
        discarded before selection, so smoothing-scale noise cannot shatter one
        response into several.
    pick : {'peak', 'longest'}
        Which surviving run is the answer. ``'peak'`` takes the run containing
        the argmax and falls back to the longest if that run did not survive.

    Returns
    -------
    dict with (...) shaped arrays
        ``duration`` (seconds, NaN where no run survived -- **missing, not
        zero**), ``onset``, ``offset``, ``threshold``, ``reference``,
        ``reference_sd``, ``peak_amplitude``, ``n_runs``, ``censored_left``,
        ``censored_right``, ``degenerate``.

    ``degenerate`` flags rows for which the threshold rule has no meaning: under
    ``'fraction'``, a trace whose peak statistic does not exceed its reference
    level (nothing to take a fraction of); under ``'sd'``, a collapsed scale.
    Those rows return NaN. They must be distinguished from rows that simply had
    no run: both are missing, but the first means "this trace has no sustained
    elevation at all" and the second means "it has one, but shorter than
    ``min_len_s``".
    """
    arr, lead = _as_rows(y)
    times = np.asarray(times, dtype=float)
    sl, t_win = _window_slice(times, window)
    seg = arr[:, sl]
    n_rows, n_win = seg.shape

    # An externally supplied reference wins over the within-epoch estimate: the
    # caller has a cleaner measurement of the same quantity than this epoch can
    # provide.
    if reference is not None:
        ref_level = np.asarray(reference, dtype=float).reshape(-1)
        if ref_level.size != n_rows:
            raise ValueError(
                f"reference has {ref_level.size} values, expected {n_rows}")
    elif reference_window is not None:
        ref_level = np.asarray(
            reference_level(arr, times, window=reference_window)['level']
        ).reshape(-1)
    else:
        ref_level = np.zeros(n_rows)

    if reference_sd is not None:
        ref_sd = np.asarray(reference_sd, dtype=float).reshape(-1)
        if ref_sd.size != n_rows:
            raise ValueError(
                f"reference_sd has {ref_sd.size} values, expected {n_rows}")
    elif reference_window is not None:
        ref_sd = np.asarray(
            reference_level(arr, times, window=reference_window)['sd']
        ).reshape(-1)
    else:
        ref_sd = np.full(n_rows, np.nan)

    pk = peak_metrics(arr, times, window=window, peak_stat=peak_stat,
                      baseline=ref_level)
    peak_amp = np.asarray(pk['peak_amplitude']).reshape(-1)

    # `degenerate` marks rows for which the threshold rule itself has no
    # meaning. Without this the comparison `y >= theta` silently returns True
    # everywhere when theta collapses onto the reference level -- a flat trace
    # would be reported as suprathreshold for the whole window, i.e. the longest
    # possible duration, which is the exact opposite of the truth.
    if mode == 'fraction':
        theta = ref_level + float(fraction) * (peak_amp - ref_level)
        degenerate = ~(peak_amp > ref_level)
    elif mode == 'sd':
        theta = ref_level + float(n_sd) * ref_sd
        degenerate = ~(ref_sd > 0)
    elif mode == 'absolute':
        if threshold is None:
            raise ValueError("mode='absolute' requires threshold")
        theta = np.full(n_rows, float(threshold))
        degenerate = np.zeros(n_rows, dtype=bool)
    else:
        raise ValueError(f"mode must be 'fraction', 'sd' or 'absolute', got {mode!r}")
    degenerate |= ~np.isfinite(theta)
    if degenerate.any():
        logger.info("threshold_duration: %d/%d rows have a degenerate threshold",
                    int(degenerate.sum()), n_rows)

    mask = (np.isfinite(seg) & (seg >= theta[:, None])
            & ~degenerate[:, None])
    min_len = max(1, int(round(float(min_len_s) * float(fs))))
    runs = contiguous_runs(mask, min_len=min_len)
    run_row, run_start, run_stop, run_len = (runs['row'], runs['start'],
                                             runs['stop'], runs['length'])
    run_at = runs['run_at']

    n_runs = np.bincount(run_row, minlength=n_rows)
    chosen = np.full(n_rows, -1, dtype=np.int64)
    if run_len.size:
        # Longest surviving run per row: scatter in ascending length order so the
        # last write (the longest) wins. Stable sort keeps ties deterministic.
        order = np.argsort(run_len, kind='stable')
        chosen[run_row[order]] = order
        if pick == 'peak':
            peak_idx = np.nanargmax(
                np.where(np.isnan(seg), -np.inf, seg), axis=1)
            at_peak = run_at[np.arange(n_rows), peak_idx]
            valid_rows = np.isfinite(seg).any(axis=1)
            chosen = np.where((at_peak >= 0) & valid_rows, at_peak, chosen)
        elif pick != 'longest':
            raise ValueError(f"pick must be 'peak' or 'longest', got {pick!r}")

    has = chosen >= 0
    dur = np.full(n_rows, np.nan)
    onset = np.full(n_rows, np.nan)
    offset = np.full(n_rows, np.nan)
    cens_l = np.zeros(n_rows, dtype=bool)
    cens_r = np.zeros(n_rows, dtype=bool)
    if has.any():
        sel = chosen[has]
        dur[has] = run_len[sel] / float(fs)
        onset[has] = t_win[run_start[sel]]
        offset[has] = t_win[run_stop[sel]]
        cens_l[has] = run_start[sel] == 0
        cens_r[has] = run_stop[sel] == n_win - 1

    out = {'duration': dur, 'onset': onset, 'offset': offset,
           'threshold': np.where(degenerate, np.nan, theta),
           'reference': ref_level, 'reference_sd': ref_sd,
           'peak_amplitude': peak_amp, 'n_runs': n_runs.astype(np.int32),
           'censored_left': cens_l, 'censored_right': cens_r,
           'degenerate': degenerate}
    return {k: v.reshape(lead) for k, v in out.items()}


def equivalent_width(y, times, fs, *, window=None, reference=None):
    """Rectified area divided by peak height -- a threshold-free width.

    ``eqw = sum(max(y - ref, 0)) * dt / (max(y) - ref)``, i.e. the width of the
    rectangle with the same area and the same height as the response. It is
    defined whenever the peak is, so it is the natural sensitivity analysis for
    the trials on which a threshold-crossing duration goes missing.

    The denominator uses the true maximum, not a percentile: this is the
    classical definition, and here the quantity wanted is the actual height of
    the rectangle, not a robust plateau level.

    Rectification happens *at the reference level* before integrating -- without
    it, excursions below the reference cancel real area and the width can come
    out negative.
    """
    arr, lead = _as_rows(y)
    sl, t_win = _window_slice(times, window)
    seg = arr[:, sl]
    ref = (np.zeros(arr.shape[0]) if reference is None
           else np.asarray(reference, dtype=float).reshape(-1))
    rect = np.clip(seg - ref[:, None], 0.0, None)
    area = np.nansum(rect, axis=1) / float(fs)
    with np.errstate(invalid='ignore'):
        height = np.nanmax(seg, axis=1) - ref
    allnan = np.isnan(seg).all(axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        eqw = np.where((height > np.finfo(float).eps) & ~allnan,
                       area / height, np.nan)
    return eqw.reshape(lead)


def timing_readout(y, times, fs, *, window=None, reference_window=None,
                   reference=None, reference_sd=None,
                   mode='fraction', fraction=0.5, threshold=None, n_sd=2.0,
                   peak_stat='p95', min_len_s=0.05, pick='peak'):
    """All timing metrics at once: duration, equivalent width, peak, latency.

    Convenience wrapper; the parameters are those of :func:`threshold_duration`.
    ``decay_time`` is returned for completeness but is identically
    ``onset + duration`` -- never put it in a model beside ``duration``.

    Returns
    -------
    dict of (...) shaped arrays.
    """
    out = threshold_duration(
        y, times, fs, window=window, reference_window=reference_window,
        reference=reference, reference_sd=reference_sd,
        mode=mode, fraction=fraction, threshold=threshold, n_sd=n_sd,
        peak_stat=peak_stat, min_len_s=min_len_s, pick=pick)
    pk = peak_metrics(y, times, window=window, peak_stat=peak_stat,
                      baseline=out['reference'])
    out['peak_latency'] = pk['peak_latency']
    out['area_latency'] = pk['area_latency']
    out['peak_amplitude_max'] = pk['peak_amplitude_max']
    out['equivalent_width'] = equivalent_width(
        y, times, fs, window=window, reference=out['reference'])
    out['decay_time'] = out['offset']
    return out
