"""Quantify the fitted rERP kernels (per-channel amplitude / latency / area).

Given the coefficient kernels from :func:`rerp.fit.fit_rerp`, extract, per
channel, the peak amplitude, peak latency, rising 50%-of-peak latency, and
signed area of the two target kernels ``up_lex`` (UP-locked) and ``off_lex``
(offset-locked), plus a provisional per-channel dominance label. The label is a
convenience for QC only -- authoritative UP-vs-offset dissociation is decided at
the group level (:mod:`rerp.group`), not per subject.
"""
import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _latency_metrics(data, times, window):
    """Per-channel peak/latency/area metrics of a kernel within ``window``.

    Parameters
    ----------
    data : np.ndarray (n_ch, n_lags)   coefficient kernel.
    times : np.ndarray (n_lags,)       lag axis in seconds.
    window : (float, float)            restrict metrics to this lag window.

    Returns
    -------
    dict[str, np.ndarray]  each of shape (n_ch,): peak_abs, peak_signed,
        peak_lat, frac50_lat, area.
    """
    t0, t1 = window
    sel = (times >= t0) & (times <= t1)
    tw = times[sel]
    d = data[:, sel]
    ai = np.argmax(np.abs(d), axis=1)
    rows = np.arange(d.shape[0])
    peak_signed = d[rows, ai]
    peak_abs = np.abs(peak_signed)
    peak_lat = tw[ai]
    # rising 50%-of-peak latency: first sample reaching 0.5*peak_abs (same sign).
    frac50 = np.full(d.shape[0], np.nan)
    for c in range(d.shape[0]):
        thr = 0.5 * peak_abs[c] * np.sign(peak_signed[c] or 1.0)
        sig = d[c] * np.sign(peak_signed[c] or 1.0)
        hits = np.where(sig >= np.abs(thr))[0]
        if hits.size:
            frac50[c] = tw[hits[0]]
    area = np.trapz(d, tw, axis=1)
    return {"peak_abs": peak_abs, "peak_signed": peak_signed,
            "peak_lat": peak_lat, "frac50_lat": frac50, "area": area}


def kernel_readout(evokeds, ch_names=None, targets=("up_lex", "off_lex"),
                   window=(0.0, 0.6), dominance_ratio=2.0):
    """Per-channel metrics table for the target kernels + dominance label.

    Parameters
    ----------
    evokeds : dict[str, mne.Evoked]   from :func:`rerp.fit.fit_rerp`.
    ch_names : list[str] | None       channel names (default: first target's).
    targets : tuple[str, ...]         kernels to quantify (default up_lex/off_lex).
    window : (float, float)           metric window (seconds post-anchor).
    dominance_ratio : float           peak-ratio to call a channel dominated by
        one target (label 'up'/'off'/'both'/'neither').

    Returns
    -------
    pandas.DataFrame  one row per channel; columns ``<target>_<metric>`` plus
        ``dominance``.
    """
    present = [t for t in targets if t in evokeds]
    if not present:
        raise ValueError(f"None of the target kernels {targets} in evokeds "
                         f"({list(evokeds)}).")
    if ch_names is None:
        ch_names = list(evokeds[present[0]].ch_names)

    out = {"channel": ch_names}
    peaks = {}
    for t in present:
        e = evokeds[t]
        m = _latency_metrics(e.data, e.times, window)
        peaks[t] = m["peak_abs"]
        for k, v in m.items():
            out[f"{t}_{k}"] = v
    df = pd.DataFrame(out)

    if len(present) == 2:
        a, b = present
        pa, pb = peaks[a], peaks[b]
        eps = 1e-12
        lab = np.full(len(df), "neither", dtype=object)
        lab[(pa > dominance_ratio * pb)] = a.replace("_lex", "")
        lab[(pb > dominance_ratio * pa)] = b.replace("_lex", "")
        both = (pa <= dominance_ratio * pb) & (pb <= dominance_ratio * pa) & \
               (np.maximum(pa, pb) > eps)
        lab[both] = "both"
        df["dominance"] = lab
    return df


def save_readout(df, path):
    """Write the per-channel readout table to CSV."""
    df.to_csv(path, index=False)
    logger.info("saved kernel readout: %s (%d channels)", path, len(df))
