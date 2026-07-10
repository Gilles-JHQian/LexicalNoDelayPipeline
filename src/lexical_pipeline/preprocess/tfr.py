"""TFR (time-frequency) epoching engine (dataset-agnostic).

Companion to :mod:`lexical_pipeline.preprocess.epoching`. Where
``save_epochs_and_bands`` produces high-gamma / band *power* epochs, this module
computes a full continuous wavelet scaleogram from the already-saved
``epoch(raw)`` derivatives and writes per-trial TFR epochs (a full frequency
axis, not a single band).

The raw epochs carry a +/-0.5 s padding (the wavelet edge buffer); after the
scaleogram we crop that padding off so the saved TFR spans exactly the window of
interest, matching the ``epoch(band)(power)`` time axis. Because the raw epochs
were already aligned to the dataset-global event ids and had their time axis
normalised when written, no ``global_event_id`` remap or ``t_offset`` is needed
here -- the task epoch axis is ``[tmin-0.5, tmax+0.5]`` and the baseline axis is
``[-1, 0.5]``, both of which become their window-of-interest after ``crop_pad``.

Output derivative tree (mirrors ``epoch(<ref>)`` but for TFR):
``derivatives/tfr(<ref>)/`` datatype ``tfr(power)`` suffix ``tfr``
``task-<output_task>`` ``proc-<phase|baseline>`` ``desc-<condition>`` ``.hdf5``.
Written with ``EpochsTFR.save`` and read back with
``mne.time_frequency.read_tfrs``.
"""
import logging

import numpy as np
from mne_bids import BIDSPath
from ieeg.timefreq.utils import wavelet_scaleogram, crop_pad, resample_tfr

logger = logging.getLogger(__name__)


def compute_tfr(epochs, f_low=2.0, f_high=249.0, k0=6, decim=20,
                fs=128, n_jobs=-1):
    """Continuous wavelet scaleogram of one Epochs object.

    Computes the magnitude scaleogram, crops the +/-0.5 s wavelet edge buffer
    that ``epoch(raw)`` deliberately kept, and (optionally) resamples the time
    axis to ``fs``. Returns an ``EpochsTFR`` of shape
    ``(n_epochs, n_channels, n_freqs, n_times)``.

    ``fs=None`` skips resampling and keeps the decimated rate (``orig/decim``).
    """
    tfr = wavelet_scaleogram(
        epochs, f_low=f_low, f_high=f_high, k0=k0, decim=decim, n_jobs=n_jobs
    )
    # Drop the +/-0.5 s edge buffer (see module docstring): task [tmin-0.5,
    # tmax+0.5] -> [tmin, tmax]; baseline [-1, 0.5] -> [-0.5, 0].
    crop_pad(tfr, "0.5s")
    if fs is not None:
        # wavelet_scaleogram leaves info['sfreq'] at the pre-decim rate while its
        # times are decimated, so derive the true (decimated) rate from the axis
        # rather than trusting info['sfreq'].
        eff_sfreq = 1.0 / float(np.median(np.diff(tfr.times)))
        resample_tfr(tfr, sfreq=fs, o_sfreq=eff_sfreq)
    # Per-trial TFR is large (trials x ch x freq x time); the magnitude
    # scaleogram does not need float64 -- halve the on-disk / in-memory size.
    tfr._data = tfr._data.astype(np.float32)
    # wavelet_scaleogram carries events/event_id but drops the epochs' metadata;
    # re-attach it so downstream (decoding label building, response-error masks)
    # keeps the per-trial resp_annotation / stim_type columns.
    if epochs.metadata is not None:
        tfr.metadata = epochs.metadata.copy()
    return tfr


def tfr_power_path(bids_root, ref, subject, output_task, processing, description):
    """BIDSPath for a ``tfr(power)`` derivative (one condition/phase or baseline)."""
    return BIDSPath(
        root=bids_root + f'/derivatives/tfr({ref})',
        subject=subject,
        task=output_task,
        datatype='tfr(power)',
        suffix='tfr',
        extension='.hdf5',
        processing=processing,
        description=description,
        check=False,
    )


def save_tfr_power(tfr, bids_root, ref, subject, output_task,
                   processing, description):
    """Save one ``EpochsTFR`` under ``derivatives/tfr(<ref>)`` datatype ``tfr(power)``.

    ``processing`` is the phase (``Cue``/``Stimulus``/.../``UP``) or ``baseline``;
    ``description`` is the condition (``Decision``/``Repeat``/``Passive``). Written
    with ``EpochsTFR.save`` (read back via ``mne.time_frequency.read_tfrs``).
    Split from the epoch computation so the driver can compute each condition's
    baseline TFR once and reuse it across phases.
    """
    outpath = tfr_power_path(
        bids_root, ref, subject, output_task, processing, description
    )
    outpath.mkdir(exist_ok=True)
    tfr.save(outpath.fpath, overwrite=True)
    logger.info(
        "Saved TFR(power) %s %s/%s %s -> %s",
        subject, description, processing, tfr.data.shape, outpath.fpath,
    )
    return outpath
