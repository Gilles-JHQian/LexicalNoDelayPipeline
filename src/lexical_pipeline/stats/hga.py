"""High-gamma-activity statistics helpers (dataset-agnostic).

Reusable machinery shared by the per-dataset HGA drivers (time_perm_bands and the
diff_* contrast scripts): trial-level outlier removal, and the window-restricted
permutation-cluster + embed/grow-extent routine that those scripts used to
duplicate inline.
"""
import logging

import numpy as np
from ieeg.calc.stats import time_perm_cluster


# Median-absolute-deviation scale factor: MAD * MAD_TO_SIGMA estimates the
# standard deviation of a normal distribution, so the thresholds below read in
# familiar "sigma" units while staying robust to the very outliers we remove.
MAD_TO_SIGMA = 1.4826


def trial_level_outlier_removal(epochs, thresh=10.0, sustained_thresh=8.0,
                                copy=False):
    """Robust per-channel outlier removal (median / MAD), in-place to NaN.

    For each channel *independently*, a trial-channel cell is flagged when its
    activity lies a robust-z beyond threshold from that channel's across-trial
    distribution, and the whole cell (all time points of that trial on that
    channel) is set to NaN. Robust-z is ``|x - median| / (MAD_TO_SIGMA * MAD)``,
    so the spread is estimated from the median absolute deviation and a handful
    of extreme cells cannot inflate it and mask themselves. Two complementary
    per-trial statistics are screened:

    * ``transient`` -- max ``|value|`` over time (brief spikes / electrical
      artifacts), thresholded at ``thresh``;
    * ``sustained`` -- mean value over time (whole-trial elevation / drift),
      thresholded at ``sustained_thresh``.

    This replaces the previous approach, which (a) took a trial mean across *all*
    channels -- diluting any channel-local artifact across the array so it never
    tripped a global fence -- and (b) leaned on a non-robust 15-SD
    ``outliers_to_nan`` whose SD was itself inflated by the outliers. It is
    intended to run on z-scored epochs, where channels are on a comparable scale.
    Thresholds are deliberately high: the aim is to catch genuinely pathological
    cells (many robust-SDs out) while acting as a near-no-op on clean data, so it
    does not trim normal heavy-tailed variation and inflate downstream variance.

    Parameters
    ----------
    epochs : mne.BaseEpochs
        Epochs to clean. Modified in-place unless ``copy=True``.
    thresh : float
        Robust-z threshold for the transient (max-over-time) statistic.
    sustained_thresh : float
        Robust-z threshold for the sustained (mean-over-time) statistic.
    copy : bool
        If True, operate on a copy.

    Returns
    -------
    mne.BaseEpochs
        The cleaned epochs (same object if ``copy=False``).
    """
    if copy:
        epochs = epochs.copy()
    data = epochs.get_data(copy=False)  # (n_trials, n_channels, n_times) view

    def _robust_z(stat):  # stat: (n_trials, n_channels) -> per-channel robust-z
        median = np.nanmedian(stat, axis=0)
        mad = np.nanmedian(np.abs(stat - median), axis=0) * MAD_TO_SIGMA
        # A flat/dead channel (MAD == 0) yields inf/nan; guard so it flags nothing.
        mad = np.where(mad == 0, np.nan, mad)
        return np.abs(stat - median) / mad

    transient = _robust_z(np.nanmax(np.abs(data), axis=2)) > thresh
    sustained = _robust_z(np.nanmean(data, axis=2)) > sustained_thresh
    bad = transient | sustained  # (n_trials, n_channels)

    n_bad = int(np.count_nonzero(bad))
    if n_bad:
        logging.info(
            f"  Robust per-channel outliers: NaN {n_bad}/{bad.size} "
            f"trial-channel cells ({100 * n_bad / bad.size:.2f}%); "
            f"transient>{thresh}, sustained>{sustained_thresh}"
        )
        # bad is (n_trials, n_channels); indexing the first two axes selects
        # whole time series, so the assignment NaNs every time point of each cell.
        data[bad] = np.nan
    return epochs


def windowed_cluster_with_extent(
    win_act, win_bsl, full_act, full_bsl,
    n_channels, n_times, w0,
    p_thresh=0.1, n_perm=5000, tails=1, ignore_adjacency=1, n_jobs=-1,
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

    Returns
    -------
    mask, pvals : np.ndarray, shape (n_channels, n_times)
        Full-axis significance mask and p-values.
    mask_w, pvals_w : np.ndarray
        The window-only mask/pvals (for the caller's sig-channel selection).
    """
    mask_w, pvals_w = time_perm_cluster(win_act, win_bsl,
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
        _, pvals_full = time_perm_cluster(full_act, full_bsl,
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
