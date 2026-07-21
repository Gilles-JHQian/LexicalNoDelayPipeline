"""Train-only channel selection for cross-validated decoding.

``SelectSignificantChannels`` is a scikit-learn transformer that keeps only the
channels whose per-channel activity separates the two decoding classes.  Placed
as the FIRST step of a decoding pipeline, it inherits scikit-learn's fit/transform
contract: ``fit`` runs on the training fold only and stores the selected channel
mask, ``transform`` applies that same mask to both the training and the held-out
test fold.  This makes the selection double-dipping-free "for free" -- the CV
splitter (``decode_cv`` / ``cv_accuracy_resolved``) clones and fits the whole
pipeline per fold, so the channels are re-selected on each training fold, and the
label-permutation null re-selects on the shuffled labels, keeping the null valid.

The selection statistic is a fast per-channel Welch t-test between the two
classes on the window-averaged activity.  It is deliberately lightweight (it runs
once per CV fold, per sliding window) rather than a permutation cluster test.

Input ``X`` is ``(n_trials, n_channels, ...)``: any trailing axes (time, or
freq x time) are averaged into a single value per trial per channel before the
t-test.  Pooled cross-subject pseudo-populations are sparse (each channel is only
non-NaN for its own subject's trials), so the test is NaN-aware and channels with
too few non-NaN trials per class are never selected.
"""

import logging

import numpy as np
from scipy.stats import ttest_ind
from sklearn.base import BaseEstimator, TransformerMixin

logger = logging.getLogger(__name__)


class SelectSignificantChannels(BaseEstimator, TransformerMixin):
    """Keep channels that separate the two classes on the training fold.

    Parameters
    ----------
    p_thresh : float
        Two-class Welch t-test p-value threshold.  A channel is kept when its
        p-value is < ``p_thresh``.  Ignored when ``top_k`` is set.
    top_k : int or None
        If set, keep the ``top_k`` channels by absolute t-statistic instead of
        thresholding on ``p_thresh``.
    min_per_class : int
        A channel is only eligible if it has at least this many non-NaN trials
        in *each* class; otherwise its t-test is undefined and it is dropped.

    Attributes
    ----------
    support_ : ndarray of bool, shape (n_channels,)
        Mask of selected channels (set by ``fit``).
    tvals_ : ndarray, shape (n_channels,)
        Per-channel t-statistic (NaN where the test was undefined).
    pvals_ : ndarray, shape (n_channels,)
        Per-channel p-value (NaN where the test was undefined).
    """

    def __init__(self, p_thresh=0.05, top_k=None, min_per_class=5):
        self.p_thresh = p_thresh
        self.top_k = top_k
        self.min_per_class = min_per_class

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        n_channels = X.shape[1]

        classes = np.unique(y)
        if classes.size != 2:
            raise ValueError(
                f"SelectSignificantChannels expects exactly 2 classes, got "
                f"{classes.size}"
            )

        # Collapse every trailing axis (time, or freq x time) to one value per
        # trial per channel.  nanmean so all-NaN slices stay NaN rather than warn.
        feat_axes = tuple(range(2, X.ndim))
        if feat_axes:
            with np.errstate(all="ignore"):
                feat = np.nanmean(X, axis=feat_axes)  # (n_trials, n_channels)
        else:
            feat = X

        a = feat[y == classes[0]]  # (n_a, n_channels)
        b = feat[y == classes[1]]  # (n_b, n_channels)

        tvals = np.full(n_channels, np.nan)
        pvals = np.full(n_channels, np.nan)

        # A channel is eligible only if both classes have enough non-NaN trials.
        eligible = (
            (np.sum(~np.isnan(a), axis=0) >= self.min_per_class)
            & (np.sum(~np.isnan(b), axis=0) >= self.min_per_class)
        )
        idx = np.flatnonzero(eligible)
        if idx.size:
            with np.errstate(all="ignore"):
                t, p = ttest_ind(
                    a[:, idx], b[:, idx],
                    axis=0, equal_var=False, nan_policy="omit",
                )
            # ttest_ind can return masked entries for degenerate channels.
            t = np.ma.filled(np.ma.asarray(t), np.nan)
            p = np.ma.filled(np.ma.asarray(p), np.nan)
            tvals[idx] = t
            pvals[idx] = p

        self.tvals_ = tvals
        self.pvals_ = pvals

        if self.top_k is not None:
            support = np.zeros(n_channels, dtype=bool)
            # Rank by |t|, sending undefined (NaN) channels to the back.
            abst = np.abs(tvals)
            abst[np.isnan(abst)] = -np.inf
            order = np.argsort(-abst)
            k = min(self.top_k, int(np.sum(np.isfinite(tvals))))
            support[order[:max(k, 1)]] = True
        else:
            support = np.isfinite(pvals) & (pvals < self.p_thresh)

        # Never return zero features: fall back to the single most-separating
        # eligible channel so the downstream pipeline always has something to fit.
        if not support.any():
            if np.isfinite(tvals).any():
                support[np.nanargmax(np.abs(tvals))] = True
                logger.warning(
                    "SelectSignificantChannels: no channel passed selection; "
                    "falling back to top-1 by |t|."
                )
            else:
                support[:] = True
                logger.warning(
                    "SelectSignificantChannels: no eligible channel (t-test "
                    "undefined everywhere); keeping all channels."
                )

        self.support_ = support
        logger.info(
            "SelectSignificantChannels: kept %d/%d channels",
            int(support.sum()), n_channels,
        )
        return self

    def transform(self, X):
        X = np.asarray(X)
        return X[:, self.support_, ...]
