"""Cutting long, onset-locked epochs from continuous high-gamma (dataset-agnostic).

The canonical epoching path (:func:`epoching.save_epochs_and_bands`) cuts a short
window around each landmark and extracts the gamma envelope inside it. That is
the right shape for landmark-locked contrasts, but it cannot show a whole trial:
widening the window means re-extracting gamma with Hilbert padding on both sides,
which is slow, memory-hungry, and -- because the driver writes with
``overwrite=True`` and does not encode the window in the filename -- destructive
to the canonical products.

The helpers here support the other route: extract gamma **once, continuously**
(``rerp.io.load_continuous_hg``), then cut arbitrary windows out of it. No
padding is needed because the epoch edges sit inside a run rather than at the
edge of a short segment, and the canonical products are never touched.

The three things that are easy to get wrong, and what is done about them:

* **Decimating onto an exact grid.** See :func:`cut_epochs_at_rate`. MNE's
  default FFT resampler is *input-length sensitive*; the fix is polyphase.
* **Silently losing trials.** ``mne.Epochs`` drops trials that overlap a ``BAD``
  annotation, renumbering what remains. :func:`condition_drop_table` recovers
  which trials went, and :func:`expand_to_full_trials` puts NaN back in their
  place so array position keeps meaning "trial i".
* **Crossing a discontinuity.** Zero-duration ``BAD boundary`` /
  ``EDGE boundary`` annotations do *not* reject in MNE, so an epoch can silently
  span a splice. :func:`assert_no_boundary_crossing` makes that loud.
"""
import logging

import numpy as np

logger = logging.getLogger(__name__)


def cut_epochs_at_rate(raw, event, times, *, fs_out, picks=None,
                       reject_by_annotation=True, verbose='error', **kwargs):
    """Cut epochs at ``raw``'s own rate, then decimate onto an exact time grid.

    Returns epochs sampled at ``fs_out`` on the grid ``times[0] + k / fs_out``
    for ``k = 0 .. (times[1] - times[0]) * fs_out``, with the first sample
    exactly at ``times[0]`` and the last exactly at ``times[1]``.

    Two details make that true, and both are load-bearing.

    **Cut high, then decimate -- do not cut at ``fs_out``.**
    ``mne.events_from_annotations`` rounds each annotation onset to the nearest
    sample of whatever rate the data currently has. Cutting at 128 Hz would
    therefore introduce +/-3.9 ms of per-trial jitter relative to the canonical
    path (which cuts at the native rate, +/-0.24 ms at 2048 Hz). That jitter is
    unrelated to the gamma estimate but is large enough to depress single-trial
    agreement with the canonical products, i.e. to corrupt the very comparison
    used to validate this route. Cutting at 512 Hz holds it to +/-0.98 ms.

    **Pad by ``decim - 1`` input samples.**
    A cut of ``[tmin, tmax]`` yields ``(tmax - tmin) * sfreq_in + 1`` samples,
    and resampling produces ``round(n_in * fs_out / sfreq_in)`` of them. To land
    on ``n_out = (tmax - tmin) * fs_out + 1`` we need ``n_in = decim * n_out``,
    hence ``decim - 1`` extra input samples. Hard-coding a pad that happens to
    work at one rate silently drops the last sample at any other: 3 samples is
    right at 512 Hz and wrong at 1024 Hz.

    **Polyphase, not the default FFT resampler.** ``Epochs.resample`` defaults to
    ``method='fft', npad='auto'``, which chooses its zero-pad length from the
    input length. FFT resampling is global, so an unlucky pad length leaks edge
    artifact through the *whole* epoch. Measured on one subject's high-gamma,
    scoring against the canonical epochs on their shared window -- all three of
    these are nominally the same 4:1 decimation:

    ==========  ====================  =========
    ``n_in``    ``npad='auto'``, FFT  polyphase
    ==========  ====================  =========
    2432        r = 0.99975           0.99975
    2434        r = 0.98702           0.99868
    2436        r = 0.99453           0.99975
    ==========  ====================  =========

    ``npad=0`` also removes the length sensitivity, but polyphase is the correct
    tool for an integer ratio and is what is used here. Every other reasonable
    decimation (``scipy.signal.decimate``, ``resample_poly``, even a bare
    ``[::4]`` slice of an already-lowpassed envelope) agrees to r = 0.99975.

    Parameters
    ----------
    raw : mne.io.BaseRaw
        Continuous data to cut from, typically the continuous high-gamma
        envelope. Its sampling rate must be an integer multiple of ``fs_out``.
    event : str or list of str
        Annotation description(s) to epoch around, as accepted by
        ``ieeg.navigate.trial_ieeg``.
    times : sequence of two floats
        ``(tmin, tmax)`` relative to the event, in seconds. Both must land on
        the ``fs_out`` grid.
    fs_out : float
        Output sampling rate. Required, and keyword-only: there is no sensible
        default, and a wrong one is a silent resampling.
    picks, reject_by_annotation, verbose, **kwargs
        Passed through to ``ieeg.navigate.trial_ieeg`` / ``mne.Epochs``.

    Returns
    -------
    mne.Epochs
        Preloaded epochs at ``fs_out``.

    Raises
    ------
    ValueError
        If the rate ratio is not an integer, if ``times`` does not land on the
        output grid, or if the resulting axis is not the expected one. The last
        check is deliberately fatal rather than a warning: an off-by-one time
        axis is invisible downstream and misaligns every later comparison.
    """
    from ieeg.navigate import trial_ieeg

    tmin, tmax = float(times[0]), float(times[1])
    sfreq_in = float(raw.info['sfreq'])
    decim = sfreq_in / float(fs_out)
    if abs(decim - round(decim)) > 1e-9:
        raise ValueError(
            f'{sfreq_in} Hz -> {fs_out} Hz is not an integer decimation '
            f'(ratio {decim:.6f}). Load the continuous data at an integer '
            f'multiple of fs_out.')
    decim = int(round(decim))

    n_out = (tmax - tmin) * fs_out
    if abs(n_out - round(n_out)) > 1e-9:
        raise ValueError(
            f'window [{tmin}, {tmax}] does not land on the {fs_out} Hz grid '
            f'({n_out:.6f} steps). Choose edges that are multiples of '
            f'1/{fs_out} s.')
    n_out = int(round(n_out)) + 1

    epochs = trial_ieeg(raw, event, [tmin, tmax + (decim - 1) / sfreq_in],
                        picks=picks, preload=True,
                        reject_by_annotation=reject_by_annotation,
                        verbose=verbose, **kwargs)
    epochs.resample(sfreq=fs_out, method='polyphase', verbose=verbose)

    t = epochs.times
    if (len(t) != n_out or abs(t[0] - tmin) > 1e-9 or abs(t[-1] - tmax) > 1e-9):
        raise ValueError(
            f'time axis is [{t[0]:.9f}, {t[-1]:.9f}] with {len(t)} samples; '
            f'expected [{tmin:.9f}, {tmax:.9f}] with {n_out}. The pad rule or '
            f'the resampler changed behaviour -- do not proceed.')
    return epochs


def condition_drop_table(epochs, *, n_expected=None):
    """Which trials of *this condition* survived, decoded from the drop log.

    ``epochs.drop_log`` has one entry per event in the **full** event array that
    ``mne.events_from_annotations`` built -- every condition, every landmark. An
    event that was not selected by ``event_id`` is logged as ``('IGNORED',)``.
    Removing those leaves exactly the events of the requested condition, in
    onset order, so entry *i* of what remains is trial *i*. An empty tuple means
    the trial was kept; anything else names the reason it was dropped.

    ``epochs.selection`` is **not** a substitute: it indexes the full event
    array, so its values run far past the number of trials in the condition (up
    to 1413 for a 160-trial condition in this dataset) and using it as a trial
    index silently mis-joins.

    Parameters
    ----------
    epochs : mne.BaseEpochs
        Epochs whose ``drop_log`` is to be decoded.
    n_expected : int, optional
        Number of trials the condition should have. Checked, and a mismatch
        raises -- if the drop log does not have the expected length then the
        positional correspondence this whole scheme rests on is already broken.

    Returns
    -------
    kept : ndarray of bool, shape (n_trials,)
        ``kept[i]`` is True if trial *i* is present in ``epochs``, in order.
        ``kept.sum()`` equals ``len(epochs)``.
    reasons : list of str
        ``reasons[i]`` is ``''`` for a kept trial, else the drop reasons joined
        by ``'|'``.

    Raises
    ------
    ValueError
        If ``n_expected`` is given and does not match, or if the number of kept
        entries disagrees with ``len(epochs)``.
    """
    rows = [tuple(r) for r in epochs.drop_log if tuple(r) != ('IGNORED',)]
    if n_expected is not None and len(rows) != n_expected:
        raise ValueError(
            f'drop_log has {len(rows)} non-IGNORED entries but {n_expected} '
            f'trials were expected. Either the condition selection differs from '
            f'the trial table or the events were built differently; the '
            f'positional trial correspondence cannot be trusted.')
    kept = np.array([len(r) == 0 for r in rows], dtype=bool)
    if int(kept.sum()) != len(epochs):
        raise ValueError(
            f'drop_log says {int(kept.sum())} trials were kept but the epochs '
            f'object holds {len(epochs)}.')
    return kept, ['' if len(r) == 0 else '|'.join(str(x) for x in r)
                  for r in rows]


def expand_to_full_trials(arr, kept, *, fill=np.nan, axis=0):
    """Re-insert dropped trials as ``fill`` so array position means "trial i".

    Downstream joins in this project are positional: row *i* of a per-trial
    feature array is row *i* of the behavioural trial table. Publishing an array
    that is merely shorter because some trials were dropped breaks that
    correspondence silently and in a way that still runs. Always publish the
    full length and mark the gaps.

    Parameters
    ----------
    arr : ndarray
        Array whose ``axis`` enumerates the *kept* trials.
    kept : array of bool
        As returned by :func:`condition_drop_table`.
    fill : scalar
        Value written for dropped trials. NaN by default -- never 0, which is a
        legal value for z-scored activity and would be read as data.
    axis : int
        Axis of ``arr`` that enumerates trials.

    Returns
    -------
    ndarray
        Same shape as ``arr`` except ``axis`` has length ``len(kept)``. Its
        dtype is promoted if needed to hold ``fill``.
    """
    kept = np.asarray(kept, dtype=bool)
    arr = np.asarray(arr)
    if arr.shape[axis] != int(kept.sum()):
        raise ValueError(
            f'arr has {arr.shape[axis]} trials along axis {axis} but `kept` '
            f'says {int(kept.sum())} were kept.')
    shape = list(arr.shape)
    shape[axis] = len(kept)
    dtype = np.result_type(arr.dtype, np.asarray(fill).dtype)
    out = np.full(shape, fill, dtype=dtype)
    idx = [slice(None)] * arr.ndim
    idx[axis] = np.flatnonzero(kept)
    out[tuple(idx)] = arr
    return out


def assert_no_boundary_crossing(raw, onsets, tmin, tmax, *,
                                descriptions=('BAD boundary', 'EDGE boundary'),
                                label=''):
    """Raise if any ``[onset+tmin, onset+tmax]`` span crosses a splice.

    ``mne.Epochs(reject_by_annotation=True)`` only rejects on annotations with
    **positive duration**. The zero-duration ``BAD boundary`` / ``EDGE boundary``
    markers that MNE writes where recordings were concatenated or a segment was
    excised do not reject, so a long epoch can silently span a discontinuity and
    look like ordinary data.

    In the dataset this was written for, no epoch of the chosen window crosses
    one today -- but only because each run's trailing ``BAD_ACQ_SKIP`` happens
    to cover the region where boundaries sit. That is a coincidence of the
    current ``derivatives/clean`` output, not a property of the design, so it is
    asserted rather than assumed.

    Parameters
    ----------
    raw : mne.io.BaseRaw
        Data whose ``annotations`` are checked.
    onsets : array of float
        Event onsets in seconds, on ``raw``'s own time axis.
    tmin, tmax : float
        Epoch window relative to each onset.
    descriptions : sequence of str
        Zero-duration annotation descriptions treated as splices.
    label : str
        Prefix for the error message, e.g. a subject id.

    Raises
    ------
    ValueError
        If any span strictly contains such a boundary. Endpoints touching a
        boundary are allowed: an epoch that starts or ends exactly on a splice
        contains no data from across it.
    """
    ann = raw.annotations
    desc = np.asarray(ann.description)
    dur = np.asarray(ann.duration, dtype=float)
    hit = np.isin(desc, list(descriptions)) & (dur <= 0)
    if not hit.any():
        return
    bounds = np.asarray(ann.onset, dtype=float)[hit]
    onsets = np.asarray(onsets, dtype=float)
    lo, hi = onsets + tmin, onsets + tmax
    crossing = ((bounds[None, :] > lo[:, None]) &
                (bounds[None, :] < hi[:, None])).any(axis=1)
    if crossing.any():
        bad = np.flatnonzero(crossing)
        raise ValueError(
            f'{label}{" " if label else ""}[{tmin}, {tmax}] spans a '
            f'zero-duration boundary on {len(bad)} trial(s): '
            f'{bad[:10].tolist()}{"..." if len(bad) > 10 else ""}. MNE does not '
            f'reject these, so the epochs would silently contain a splice.')
    logger.info('%s no boundary crossings over [%s, %s] for %d trials (%d '
                'zero-duration boundaries present)',
                label or 'boundary check:', tmin, tmax, len(onsets), int(hit.sum()))


def relock_to_landmark(Y, times, fs, landmark, *, out_window):
    """Re-align each trial to its own landmark, by shifting rather than re-cutting.

    Once a whole trial is in hand, locking to a different landmark is a per-trial
    integer shift of an array that is already on disk -- there is no reason to go
    back to the continuous data and cut again. Output sample *k* of trial *i*
    holds the input value at ``out_window[0] + k/fs + landmark[i]``.

    **Shifts are rounded to the nearest sample, never interpolated.** At 128 Hz a
    landmark can miss the grid by at most half a sample (3.9 ms); resampling each
    trial onto its own sub-sample offset would instead give every trial a
    slightly different effective smoothing kernel, which is a per-trial filter
    difference masquerading as data.

    **Out-of-range samples are NaN, not zero.** A trial whose window runs past the
    end of the epoch has no data there, and zero is a legal value for z-scored
    activity; filling with it would be read as a measurement. Trials whose
    landmark is itself missing come back entirely NaN.

    Parameters
    ----------
    Y : array_like, shape (n_trials, n_times)
        Data on the axis given by *times*.
    times : array_like, shape (n_times,)
        Uniformly spaced time axis of *Y*, seconds.
    fs : float
        Sampling rate of *times*, Hz.
    landmark : array_like, shape (n_trials,)
        Per-trial landmark time on the *times* axis. NaN is allowed.
    out_window : tuple of (float, float)
        ``(lo, hi)`` of the output axis, relative to the landmark. Both edges
        must land on the ``1/fs`` grid. Keyword-only and required: a default here
        would silently decide how much of each trial survives the shift.

    Returns
    -------
    Y_out : ndarray, shape (n_trials, n_out)
    t_out : ndarray, shape (n_out,)
        ``lo + k/fs``, with the last sample exactly at ``hi``.
    coverage : ndarray, shape (n_out,)
        Fraction of trials with real data at each output sample. Crop to where
        this is 1.0 rather than publishing a window whose trial set shrinks with
        time -- a shrinking set is a selection on whatever drives the landmark.

    Raises
    ------
    ValueError
        If ``out_window`` does not land on the sampling grid. Fatal rather than
        rounded, matching :func:`cut_epochs_at_rate`: a window edge that is off
        the grid yields an axis whose last sample is not where the caller asked,
        and nothing downstream can see that.
    """
    Y = np.asarray(Y, dtype=float)
    times = np.asarray(times, dtype=float)
    lm = np.asarray(landmark, dtype=float)
    if Y.shape[0] != lm.shape[0]:
        raise ValueError(f'Y has {Y.shape[0]} trials but landmark has {lm.shape[0]}')
    lo, hi = float(out_window[0]), float(out_window[1])
    span = (hi - lo) * fs
    if abs(span - round(span)) > 1e-9:
        raise ValueError(
            f'out_window [{lo}, {hi}] spans {span:.6f} samples at {fs} Hz, not a '
            f'whole number. Choose edges that are multiples of 1/{fs} s.')
    n_out = int(round(span)) + 1
    t_out = lo + np.arange(n_out) / float(fs)

    base = np.round((t_out - times[0]) * fs).astype(np.int64)
    idx = base[None, :] + np.round(np.nan_to_num(lm) * fs).astype(np.int64)[:, None]
    ok = (idx >= 0) & (idx < len(times)) & np.isfinite(lm)[:, None]
    out = np.full((len(Y), n_out), np.nan)
    rows = np.broadcast_to(np.arange(len(Y))[:, None], idx.shape)
    out[ok] = Y[rows[ok], np.clip(idx, 0, len(times) - 1)[ok]]
    return out, t_out, ok.mean(axis=0)
