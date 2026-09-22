"""Continuous high-gamma extraction + pre-Cue baseline normalization for rERP.

The overlap-corrected regression-ERP (rERP / "unfold" deconvolution) fit needs
the high-gamma (HG) envelope as ONE CONTINUOUS ``Raw`` on the full
(concatenated-run) recording timeline, so that overlapping event responses can
be deconvolved. This differs from the epoched HGA engine
(``epoching.save_epochs_and_bands``), which runs ``gamma.extract`` on short
per-phase epochs.

Pipeline here:
  clean/bipolar EDF  --raw_from_layout-->  Raw (broadband)
    -> reference (CAR / wm / lap / bipolar, mirroring extract_ieeg_epochs)
    -> resample to ``pre_gamma_fs`` (default 512 Hz; keeps the 70-200 Hz band
       well within Nyquist while cutting the continuous filter-bank-Hilbert
       memory/compute ~4x vs native 2048 Hz)
    -> gamma.extract (BaseRaw overload; filter-bank Hilbert envelope, band 70-200)
    -> resample to ``fs`` (default 128 Hz)
  Then ``baseline_normalize`` z-scores each channel with a pooled pre-Cue
  baseline (same z-units as the epoched pipeline; see
  ``stats.rescale(mode='zscore')`` in ``time_perm_bands``). Crucially the
  z-score uses a SINGLE per-channel (mu, sd) pooled over all good pre-Cue spans
  and is applied to the whole continuous trace -- it keeps continuity (required
  for overlap regression) and, being a per-channel affine rescale, does not
  change kernel shapes, only their units. Per-trial baseline *subtraction* is
  intentionally NOT done (there are no epochs); slow drift is left to the fit
  intercept plus an optional gentle high-pass.

Dataset-agnostic: the caller passes the referencing scheme, band, fs, and the
baseline onset samples (which trials' pre-Cue spans to pool -- e.g. non-NOISY_BSL
Cue onsets). No task vocabulary lives here.
"""
import logging

import mne
import numpy as np
from ieeg.io import raw_from_layout
from ieeg.timefreq import gamma

from lexical_pipeline.preprocess.epoching import (
    set_laplacian_reference,
    set_white_matter_reference,
)

logger = logging.getLogger(__name__)


def load_continuous_hg(
    bids_layout,
    subject,
    ref="car",
    band=(70, 200),
    fs=128,
    pre_gamma_fs=512,
    drop_trigger=True,
    n_jobs=-1,
    **kwargs,
):
    """Load the continuous broadband derivative and return its HG envelope Raw.

    Mirrors the load/reference block of ``extract_ieeg_epochs.preproc`` but runs
    ``gamma.extract`` on the CONTINUOUS ``Raw`` (not on epochs).

    Parameters
    ----------
    bids_layout : bids.layout.BIDSLayout
        Layout with derivatives enabled (``BIDSLayout(root, derivatives=True)``).
    subject : str
        BIDS subject label without the ``sub-`` prefix, e.g. ``"D0028"``.
    ref : {"car", "bipolar", "wm", "lap"}
        Reference scheme. ``car`` reads ``derivatives/clean`` and applies an
        average reference (+ ``<subject>_`` channel prefix, as the epoched
        pipeline does); ``bipolar`` reads ``derivatives/bipolar`` as-is.
    band : (float, float)
        High-gamma passband handed to ``gamma.extract`` (default (70, 200), the
        band used by this dataset's epoched pipeline).
    fs : int
        Final sampling rate of the returned HG envelope (default 128 Hz).
    pre_gamma_fs : int | None
        Resample the broadband Raw to this rate BEFORE ``gamma.extract`` to bound
        memory (default 512). ``None`` keeps the native rate. Must exceed
        ``2 * band[1]`` (>= 400 Hz for a 200 Hz upper edge).
    drop_trigger : bool
        Drop a ``Trigger`` channel if present.
    n_jobs : int
        Workers for resampling and gamma extraction; bound to allocated CPUs
        in batch jobs. The historical default remains all available workers.
    **kwargs
        Forwarded to ``raw_from_layout`` (e.g. ``acquisition``/``run`` filters).

    Returns
    -------
    raw_hg : mne.io.Raw
        Continuous HG envelope at ``fs`` Hz (preloaded).
    events : np.ndarray, shape (n_events, 3)
        From ``mne.events_from_annotations`` at ``fs`` Hz.
    event_id : dict
        Hierarchical annotation-name -> integer code.
    """
    if pre_gamma_fs is not None and pre_gamma_fs <= 2 * band[1]:
        raise ValueError(
            f"pre_gamma_fs={pre_gamma_fs} must exceed 2*band[1]={2 * band[1]} "
            "to represent the high-gamma band without aliasing."
        )

    derivatives = "bipolar" if ref == "bipolar" else "clean"
    dlayout = bids_layout.derivatives["derivatives/" + derivatives]

    def _extract_run(raw):
        """One run: drop -> reference -> pre-gamma resample -> HG envelope -> resample."""
        raw.drop_channels(raw.info["bads"])
        raw.load_data()
        if drop_trigger and "Trigger" in raw.ch_names:
            raw.drop_channels(["Trigger"])
        ch_type = raw.get_channel_types(only_data_chs=True)[0]
        if ref == "car":
            raw = raw.set_eeg_reference(ref_channels="average", ch_type=ch_type)
            raw.rename_channels(lambda x: f"{subject}_{x}")
        elif ref == "wm":
            raw = set_white_matter_reference(raw)
        elif ref == "lap":
            raw = set_laplacian_reference(raw)
        elif ref == "bipolar":
            pass
        else:
            raise ValueError(f"Unknown reference: {ref}")
        # EDF/reference can leave data float32; MNE resample needs float64.
        if raw._data.dtype != np.float64:
            raw._data = raw._data.astype(np.float64)
        if pre_gamma_fs is not None and raw.info["sfreq"] > pre_gamma_fs:
            raw.resample(sfreq=pre_gamma_fs, n_jobs=n_jobs)
        raw = gamma.extract(raw, passband=band, copy=False, n_jobs=n_jobs)
        if raw._data.dtype != np.float64:
            raw._data = raw._data.astype(np.float64)
        raw.resample(sfreq=fs, n_jobs=n_jobs)
        return raw

    # Per-run HG extraction, then concatenate the envelopes. This bounds the
    # continuous filter-bank-Hilbert working set to a single run (~4x less peak
    # memory than running gamma on the whole concatenated recording -- ~175G ->
    # ~40G for the largest subjects). CAR is a per-timepoint spatial average, so
    # per-run is identical to whole-recording; only negligible Hilbert edge
    # effects differ, now confined to each run's own boundaries.
    runs = dlayout.get(return_type="id", target="run", subject=subject,
                       extension=".edf", desc=derivatives, **kwargs)
    logger.info("sub-%s: per-run HG extraction over %d run(s), ref=%s",
                subject, len(runs) if runs else 1, ref)
    hg = []
    if runs:
        for r in runs:
            raw = raw_from_layout(dlayout, subject=subject, run=[r],
                                  extension=".edf", desc=derivatives, **kwargs)
            hg.append(_extract_run(raw))
    else:
        raw = raw_from_layout(dlayout, subject=subject, extension=".edf",
                              desc=derivatives, **kwargs)
        hg.append(_extract_run(raw))

    if len(hg) > 1:
        # Bads can differ per run; keep the channels common to all runs, in one
        # consistent order, so the envelopes concatenate cleanly.
        common = [c for c in hg[0].ch_names
                  if all(c in r.ch_names for r in hg[1:])]
        for r in hg:
            r.pick(common)
            r.reorder_channels(common)
        raw_hg = mne.concatenate_raws(hg)
    else:
        raw_hg = hg[0]

    # Events at the FINAL rate; annotations are time-based so this is exact.
    events, event_id = mne.events_from_annotations(raw_hg)
    return raw_hg, events, event_id


def pooled_baseline_stats(raw_hg, onset_samples, tmin=-0.5, tmax=0.0):
    """Per-channel mean/SD pooled over the [tmin, tmax] span before each onset.

    Parameters
    ----------
    raw_hg : mne.io.Raw
        Continuous HG envelope.
    onset_samples : array-like of int
        Sample indices (at ``raw_hg`` sfreq) of the baseline anchor events
        (e.g. good, non-NOISY_BSL Cue onsets).
    tmin, tmax : float
        Baseline window in seconds relative to each onset (default the pre-Cue
        [-0.5, 0] used by the epoched pipeline).

    Returns
    -------
    mu, sd : np.ndarray, shape (n_channels,)
        Per-channel baseline mean and (population) SD over all pooled samples.
        ``sd`` has zeros replaced by 1.0 to avoid divide-by-zero.
    """
    data = raw_hg.get_data()  # (n_ch, n_times)
    sf = raw_hg.info["sfreq"]
    n_times = data.shape[1]
    a = int(round(tmin * sf))
    b = int(round(tmax * sf))
    cols = []
    for s in np.asarray(onset_samples, dtype=int):
        lo, hi = s + a, s + b
        if lo < 0 or hi > n_times or hi <= lo:
            continue
        cols.append(np.arange(lo, hi))
    if not cols:
        raise ValueError("No valid baseline spans (check onset_samples / window).")
    idx = np.concatenate(cols)
    base = data[:, idx]
    mu = base.mean(axis=1)
    sd = base.std(axis=1)
    sd[sd == 0] = 1.0
    logger.info("Baseline: pooled %d samples from %d spans over %d channels",
                idx.size, len(cols), data.shape[0])
    return mu, sd


def baseline_normalize(raw_hg, onset_samples, tmin=-0.5, tmax=0.0,
                       log10=False, highpass=None):
    """Z-score each channel of the continuous HG Raw by a pooled pre-Cue baseline.

    In-place. Optionally log10-transforms first (HG is ~log-normal) and/or
    applies a gentle high-pass for slow-drift removal before z-scoring. The
    z-score is a single per-channel affine map, so it preserves continuity and
    does not distort kernel shapes -- only units.

    Parameters
    ----------
    raw_hg : mne.io.Raw
        Continuous HG envelope (modified in place).
    onset_samples : array-like of int
        Baseline anchor samples (see ``pooled_baseline_stats``).
    tmin, tmax : float
        Baseline window (seconds).
    log10 : bool
        Apply ``log10`` before z-scoring (variance stabilization).
    highpass : float | None
        If set, high-pass the envelope at this frequency (Hz) before z-scoring
        to remove non-stationary drift (e.g. 0.2).

    Returns
    -------
    raw_hg : mne.io.Raw
        The same object, z-scored.
    """
    if log10:
        d = raw_hg.get_data()
        if np.any(d <= 0):
            d = np.clip(d, np.finfo(float).tiny, None)
        raw_hg._data[...] = np.log10(d)
    if highpass is not None:
        raw_hg.filter(l_freq=highpass, h_freq=None, n_jobs=-1)
    mu, sd = pooled_baseline_stats(raw_hg, onset_samples, tmin=tmin, tmax=tmax)
    raw_hg._data[...] = (raw_hg._data - mu[:, None]) / sd[:, None]
    return raw_hg
