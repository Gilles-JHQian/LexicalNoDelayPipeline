"""Cross-validated decoding with class-wise, fold-local imputation.

Forward patterns use MNE LinearModel ``patterns_`` inverse-transformed through
the fitted preprocessing pipeline, matching the original decoding contract.
The windowed entry point preserves shuffled accuracy/pattern draws and corrects
signed clusters over every window/channel in one family. Overlapping training
folds are not independent observations for pattern significance.
"""

import gc

import numpy as np
from sklearn.metrics import get_scorer
from sklearn.base import clone
from joblib import Parallel, delayed
from mne.decoding import get_coef
from .patterns import fit_checked, pattern_cluster_family
from tqdm import tqdm
import logging

logger = logging.getLogger(__name__)


def feature_mixup(x_cls, alpha=1.0, rng=None):
    """Per-feature NaN interpolation using mixup.

    For each feature position (channel, time), NaN values across samples are
    replaced by a convex combination of two randomly chosen non-NaN values at
    that same feature position.  This is much more suitable than row-level
    mixup when every sample has *some* NaN but no single feature is entirely
    NaN across all samples.

    Parameters
    ----------
    x_cls : ndarray, shape (n_samples, ...)
        Data for one class.  First axis is the sample/epoch axis.
    alpha : float
        Beta distribution parameter (default 1.0 = uniform on [0, 1]).
    rng : int | np.random.RandomState | None
        Random state for reproducibility.

    Returns
    -------
    None – ``x_cls`` is modified **in-place**.
    """
    if rng is None:
        rng = np.random.RandomState()
    elif isinstance(rng, (int, np.integer)):
        rng = np.random.RandomState(rng)

    n_samples = x_cls.shape[0]
    # flatten features: (n_samples, n_features)
    x_2d = x_cls.reshape(n_samples, -1)
    n_features = x_2d.shape[1]

    nan_mask = np.isnan(x_2d)
    if not nan_mask.any():
        return

    valid_mask = ~nan_mask
    valid_counts = valid_mask.sum(axis=0)  # (n_features,)

    # NaN cell coordinates (row = sample, col = feature)
    nan_rows, nan_cols = np.where(nan_mask)
    if nan_rows.size == 0:
        return
    col_counts = valid_counts[nan_cols]  # #valid samples in each NaN cell's column

    # --- Columns with 0 valid samples: fill NaNs with standard-normal noise ---
    zero_sel = col_counts == 0
    if zero_sel.any():
        n_zero = int(zero_sel.sum())
        x_2d[nan_rows[zero_sel], nan_cols[zero_sel]] = rng.normal(0, 1, n_zero)

    # --- Columns with >=1 valid sample: mixup gather ---
    # Build a flat lookup of valid (row) indices grouped by feature column so we
    # can map a uniform draw in [0, n_valid_col) to an actual valid row without a
    # per-feature Python loop (inverse-CDF gather via cumsum + offset).
    pos_sel = col_counts >= 1
    if pos_sel.any():
        # Build a flat table of valid sample-row indices grouped by feature.
        # np.where on the transpose iterates feature-major, so feat_idx is sorted
        # ascending and samp_idx[k] is a valid sample row for feature feat_idx[k].
        feat_idx, samp_idx = np.where(valid_mask.T)
        valid_rows_flat = samp_idx  # (total_valid,), blocked by feature
        # start offset of each feature's block within valid_rows_flat
        col_offsets = np.zeros(n_features + 1, dtype=np.int64)
        np.cumsum(valid_counts, out=col_offsets[1:])

        sel_rows = nan_rows[pos_sel]
        sel_cols = nan_cols[pos_sel]
        sel_counts = col_counts[pos_sel].astype(np.int64)
        sel_offsets = col_offsets[sel_cols]
        n_sel = sel_rows.size

        def _gather_valid():
            # draw a uniform valid-position per NaN cell, map to a real row
            u = (rng.random_sample(n_sel) * sel_counts).astype(np.int64)
            np.minimum(u, sel_counts - 1, out=u)  # guard against u == count
            return valid_rows_flat[sel_offsets + u]

        src1 = _gather_valid()
        src2 = _gather_valid()
        lam = rng.beta(alpha, alpha, size=n_sel)
        lam = np.maximum(lam, 1.0 - lam)  # ensure coefficient >= 0.5

        v1 = x_2d[src1, sel_cols]
        v2 = x_2d[src2, sel_cols]
        # Columns with exactly 1 valid sample: src1 == src2 == that sample, so the
        # convex combination collapses to a copy of the single valid value — no
        # special-casing needed.
        x_2d[sel_rows, sel_cols] = lam * v1 + (1.0 - lam) * v2


def classwise_feature_mixup(X_train, y_train):
    """Impute each training class separately, using only fold-local donors."""
    for cls in np.unique(y_train):
        idx = y_train == cls
        x_cls = X_train[idx]
        feature_mixup(x_cls, alpha=1.0, rng=42)
        X_train[idx] = x_cls


# reuse sample_fold from the existing decoder module
def sample_fold(
    X,
    y,
    train_idx,
    test_idx,
):
    """Split and impute within each training class; never use held-out donors."""
    X_train, X_test = X[train_idx].copy(), X[test_idx].copy()
    y_train, y_test = y[train_idx].copy(), y[test_idx].copy()

    classwise_feature_mixup(X_train, y_train)

    # fill remaining test NaN with noise (seeded for run-to-run reproducibility)
    is_nan_test = np.isnan(X_test)
    if is_nan_test.any():
        test_rng = np.random.RandomState(42)
        X_test[is_nan_test] = test_rng.normal(0, 1, int(np.sum(is_nan_test)))

    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# Main function
# ---------------------------------------------------------------------------

def decode_permutation_scores(
    X,
    y,
    cv,
    decoder,
    n_jobs: int = -1,
    n_permutations: int = 10,
    scoring: str = "accuracy",
    random_state: int = 42,
    use_pattern: bool = False,
):
    """Cross-validated permutation decoding with optional pattern extraction.

    When ``use_pattern=False`` (default), this function behaves identically to
    ``deocder.decode_permutation_scores``: it returns observed accuracy scores,
    permutation accuracy scores, and a p-value.

    When ``use_pattern=True``, observed spatial patterns are extracted via
    ``get_coef(pipeline, 'patterns_', inverse_transform=True)`` for each CV
    fold. This legacy entry point returns no pattern null. Use
    decode_windowed_permutation for valid permutation pattern inference.

    Parameters
    ----------
    X : ndarray, shape (n_epochs, n_channels, n_times)
        Neural time series data.
    y : ndarray, shape (n_epochs,)
        Class labels.
    cv : cross-validation splitter
        E.g. ``MinimumNaNSplit`` or ``StratifiedKFold``.
    decoder : sklearn estimator / pipeline
        The classification pipeline.  When ``use_pattern=True``, the pipeline
        must expose a binary decision_function.
    n_jobs : int
        Number of parallel jobs (default ``-1`` = all cores).
    n_permutations : int
        Number of label permutations per fold (default 10).
    scoring : str
        Scoring metric name understood by ``sklearn.metrics.get_scorer``
        (default ``"accuracy"``).
    random_state : int
        Seed for reproducibility (default 42).
    use_pattern : bool
        If ``True``, also compute and return pattern-based results
        (default ``False``).

    Returns
    -------
    If ``use_pattern=False``:
        obs_scores : list[float]
            Observed score per CV fold.
        perm_scores : ndarray, shape (n_folds, n_permutations)
            Permutation scores per fold.
        p_value : float
            Proportion of mean-permutation scores >= mean observed score.

    If ``use_pattern=True``:
        obs_scores : list[float]
            Observed accuracy score per CV fold.
        perm_scores : ndarray, shape (n_folds, n_permutations)
            Permutation accuracy scores per fold.
        p_value : float
            Accuracy-based p-value.
        pattern_obs : ndarray, shape (n_folds, n_channels, n_times)
            Observed patterns per CV fold.
    """
    scorer = get_scorer(scoring)

    # --- NaN diagnostics --- (scan X once, reuse the boolean mask)
    nan_mask = np.isnan(X)
    feature_axes = tuple(range(1, X.ndim))
    nan_per_epoch_mask = nan_mask.any(axis=feature_axes)  # (n_epochs,)
    nan_per_epoch = nan_per_epoch_mask.sum()
    nan_per_channel = nan_mask.any(axis=(0, 2)).sum() if X.ndim == 3 else None
    total_nans = nan_mask.sum()
    logger.info("X shape: %s, y shape: %s", X.shape, y.shape)
    logger.info("Total NaN elements: %d / %d (%.2f%%)",
                total_nans, X.size, 100 * total_nans / X.size)
    logger.info("Epochs with any NaN: %d / %d", nan_per_epoch, X.shape[0])
    if nan_per_channel is not None:
        logger.info("Channels with any NaN: %d / %d", nan_per_channel, X.shape[1])
    for cls in np.unique(y):
        cls_mask = y == cls
        cls_nan = nan_per_epoch_mask[cls_mask].sum()
        logger.info("  Class %s: %d total, %d with NaN, %d clean",
                     cls, cls_mask.sum(), cls_nan, cls_mask.sum() - cls_nan)

    splits = list(cv.split(X, y))
    if len(splits) == 0:
        raise ValueError("CV splitter produced no splits")

    obs_scores = []
    perm_scores = []

    # pattern containers (only used when use_pattern=True)
    pattern_obs_list = [] if use_pattern else None

    for tr, te in tqdm(splits, desc="Cross-validation"):
        dec = clone(decoder)
        X_train, X_test, y_train, y_test = sample_fold(X, y, tr, te)

        # ---- observed ----
        fit_checked(dec, X_train, y_train)
        observed_score = scorer(dec, X_test, y_test)
        obs_scores.append(observed_score)

        if use_pattern:
            observed_pattern = get_coef(
                dec, "patterns_", inverse_transform=True,
            )
            pattern_obs_list.append(observed_pattern)

        # ---- permutations ----
        rng_fold = np.random.RandomState(random_state)
        seeds_fold = rng_fold.randint(0, 2**31 - 1, size=n_permutations)

        def one_perm(seed):
            r = np.random.RandomState(seed)
            y_train_perm = y_train.copy()
            r.shuffle(y_train_perm)
            # Class-wise imputation is label-dependent, so every null draw must
            # rebuild the training fold from raw data using its shuffled labels.
            X_train_perm = X[tr].copy()
            classwise_feature_mixup(X_train_perm, y_train_perm)
            dec_p = clone(dec)
            fit_checked(dec_p, X_train_perm, y_train_perm,
                        allow_nonconvergence=True)
            acc = scorer(dec_p, X_test, y_test)
            return acc

        results_perm = Parallel(n_jobs=n_jobs)(
            delayed(one_perm)(s) for s in tqdm(seeds_fold, desc="Permutations")
        )

        perm_scores.append(np.asarray(results_perm))

        # Free per-fold intermediates
        del dec, X_train, X_test, y_train, y_test, results_perm
        gc.collect()

    # ---- aggregate accuracy ----
    score = np.mean(obs_scores)
    perm_scores = np.stack(perm_scores)  # (n_folds, n_permutations)

    # p-value (greater-is-better metric)
    p_value = (np.sum(perm_scores.mean(axis=0) >= score) + 1.0) / (n_permutations + 1.0)

    if not use_pattern:
        return obs_scores, perm_scores, p_value

    # ---- observed patterns only (no permutation patterns) ----
    pattern_obs = np.stack(pattern_obs_list)        # (n_folds, n_chn, n_times)

    return (
        obs_scores,
        perm_scores,
        p_value,
        pattern_obs,
    )


# ---------------------------------------------------------------------------
# Sign-flip testing
# ---------------------------------------------------------------------------

def decode_cv(X, y, cv, decoder, scoring="accuracy", use_pattern=False):
    """Cross-validate and return per-fold accuracy scores (and patterns).

    Unlike ``decode_permutation_scores``, this function does **not** run
    permutations.  Statistical significance is assessed downstream via
    ``sign_flip_test`` or ``sign_flip_cluster_1d``.

    Parameters
    ----------
    X : ndarray, shape (n_epochs, n_channels, n_times)
    y : ndarray, shape (n_epochs,)
    cv : cross-validation splitter
    decoder : sklearn pipeline
        When *use_pattern* is True, must expose a binary decision_function.
    scoring : str
    use_pattern : bool

    Returns
    -------
    obs_scores : ndarray, shape (n_folds,)
    pattern_obs : ndarray, shape (n_folds, n_channels, n_times)
        Only returned when *use_pattern* is ``True``.
    """
    scorer = get_scorer(scoring)
    logger.info("decode_cv: X shape=%s, y shape=%s, use_pattern=%s",
                X.shape, y.shape, use_pattern)

    splits = list(cv.split(X, y))
    if not splits:
        raise ValueError("CV splitter produced no splits")

    obs_scores = []
    pattern_list = [] if use_pattern else None

    for tr, te in tqdm(splits, desc="Cross-validation"):
        dec = clone(decoder)
        X_train, X_test, y_train, y_test = sample_fold(X, y, tr, te)
        fit_checked(dec, X_train, y_train)
        obs_scores.append(scorer(dec, X_test, y_test))
        if use_pattern:
            pattern_list.append(
                get_coef(dec, "patterns_", inverse_transform=True)
            )
        del dec, X_train, X_test, y_train, y_test
        gc.collect()

    obs_scores = np.array(obs_scores)
    if use_pattern:
        return obs_scores, np.stack(pattern_list)
    return obs_scores


# ---------------------------------------------------------------------------
# Label-permutation testing for time-resolved accuracy
# ---------------------------------------------------------------------------

def cv_accuracy_resolved(X, y, cv, decoder, win_starts, window_samples,
                         scoring="accuracy"):
    """Mean cross-validated accuracy per sliding window for one label vector.

    This is the work-horse for the label-permutation null: pass a *shuffled*
    ``y`` and it returns the mean (across folds) decoding accuracy at every
    sliding window.  The same shuffled ``y`` is used for all windows, so the
    temporal autocorrelation structure of the null is preserved (required for a
    valid cluster-level test).

    Parameters
    ----------
    X : ndarray, shape (n_epochs, n_channels, n_times)
    y : ndarray, shape (n_epochs,)
        True or permuted labels.
    cv : cross-validation splitter
    decoder : sklearn pipeline
    win_starts : sequence[int]
        Start sample index of each sliding window.
    window_samples : int
        Window length in samples.
    scoring : str

    Returns
    -------
    acc : ndarray, shape (n_windows,)
        Mean fold accuracy at each window.
    """
    scorer = get_scorer(scoring)
    acc = np.empty(len(win_starts), dtype=float)
    for t_idx, start in enumerate(win_starts):
        Xw = X[..., start:start + window_samples]
        fold_scores = []
        for tr, te in cv.split(Xw, y):
            dec = clone(decoder)
            X_train, X_test, y_train, y_test = sample_fold(Xw, y, tr, te)
            fit_checked(dec, X_train, y_train)
            fold_scores.append(scorer(dec, X_test, y_test))
            del dec, X_train, X_test, y_train, y_test
        acc[t_idx] = np.mean(fold_scores)
    return acc


def permutation_cluster_1d(obs, perm, p_thresh=0.05, cluster_alpha=0.05,
                           tails=1):
    """Cluster correction for 1-D (time) data from a label-permutation null.

    Each time point is standardised against the empirical permutation
    distribution (``z = (obs - null_mean) / null_std``).  Suprathreshold runs
    form clusters whose mass (sum of ``|z|``) is compared to the null
    distribution of maximum cluster mass built from the permutations
    themselves.  Standardising against the empirical null means the test is
    robust to the exact chance level (e.g. class imbalance), unlike a fixed
    ``1/n_classes`` reference.

    Parameters
    ----------
    obs : ndarray, shape (n_time,)
        Observed statistic per time point (e.g. mean accuracy across folds).
    perm : ndarray, shape (n_perm, n_time)
        Permutation null statistic per time point.
    p_thresh : float
        Cluster-forming threshold (converted to a z-critical value).
    cluster_alpha : float
        Cluster-level significance threshold.
    tails : {1, 2}
        1 = one-tailed (H1: obs > chance), 2 = two-tailed.

    Returns
    -------
    mask : ndarray, shape (n_time,), dtype bool
    p_corrected : ndarray, shape (n_time,)
    """
    from scipy.ndimage import label as nd_label
    from scipy.stats import norm

    obs = np.asarray(obs, dtype=float)
    perm = np.asarray(perm, dtype=float)
    n_perm, n_time = perm.shape

    null_mean = perm.mean(axis=0)
    null_std = np.maximum(perm.std(axis=0, ddof=1), 1e-12)
    z_obs = (obs - null_mean) / null_std
    z_perm = (perm - null_mean) / null_std

    z_crit = norm.ppf(1 - p_thresh) if tails == 1 else norm.ppf(1 - p_thresh / 2)

    def _clusters(z):
        sig = z > z_crit if tails == 1 else np.abs(z) > z_crit
        labeled, n_cl = nd_label(sig)
        masses, slices = [], []
        for ci in range(1, n_cl + 1):
            idx = labeled == ci
            masses.append(float(np.sum(np.abs(z[idx]))))
            pos = np.where(idx)[0]
            slices.append((pos[0], pos[-1] + 1))
        return slices, masses

    obs_slices, obs_masses = _clusters(z_obs)

    null_max = np.zeros(n_perm)
    for p in range(n_perm):
        _, masses = _clusters(z_perm[p])
        null_max[p] = max(masses) if masses else 0.0

    mask = np.zeros(n_time, dtype=bool)
    p_corrected = np.ones(n_time)
    for (start, end), mass in zip(obs_slices, obs_masses):
        p_cl = (1.0 + np.sum(null_max >= mass)) / (n_perm + 1.0)
        p_corrected[start:end] = p_cl
        if p_cl <= cluster_alpha:
            mask[start:end] = True

    return mask, p_corrected


def _generate_sign_flips(n_folds, max_exact=20):
    """Generate all sign-flip combinations.

    When *n_folds* <= *max_exact*, all ``2**n_folds`` combinations are
    enumerated exhaustively.  Otherwise, ``2**max_exact`` random
    combinations are drawn.

    Returns
    -------
    signs : ndarray, shape (n_flips, n_folds), values in {-1, +1}
    """
    if n_folds <= max_exact:
        n_flips = 2 ** n_folds
        # Vectorized: bit-shift to extract each bit position
        indices = np.arange(n_flips, dtype=np.int32)[:, np.newaxis]
        bits = np.arange(n_folds, dtype=np.int32)[np.newaxis, :]
        signs = np.where((indices >> bits) & 1, 1, -1)
    else:
        n_flips = 2 ** max_exact
        rng = np.random.RandomState(42)
        signs = rng.choice([-1, 1], size=(n_flips, n_folds))
    return signs


_SIGN_FLIP_BATCH = 64  # batch size to control memory in vectorized sign-flip


def sign_flip_test(fold_values, chance=0.0, tails=1):
    """Pointwise sign-flip test on fold-level values.

    Fully vectorized with batched broadcasting to control memory.

    Parameters
    ----------
    fold_values : ndarray, shape (n_folds, ...)
    chance : float
        Value subtracted before testing (e.g. ``1/n_classes`` for accuracy).
    tails : {1, 2}
        1 = one-tailed (H1: mean > chance).
        2 = two-tailed (H1: mean != chance).

    Returns
    -------
    p_value : float or ndarray, shape (...)
    """
    centered = np.asarray(fold_values, dtype=float) - chance
    n_folds = centered.shape[0]
    obs_mean = np.mean(centered, axis=0)

    signs_all = _generate_sign_flips(n_folds)  # (n_flips, n_folds)
    n_flips = signs_all.shape[0]
    extra_dims = centered.ndim - 1

    count = np.zeros_like(obs_mean, dtype=float)
    batch = _SIGN_FLIP_BATCH
    for start in range(0, n_flips, batch):
        end = min(start + batch, n_flips)
        # s_batch: (batch, n_folds, 1, 1, ...)
        s_batch = signs_all[start:end].reshape(
            end - start, n_folds, *([1] * extra_dims)
        )
        # null_means: (batch, ...)
        null_means = np.mean(centered[np.newaxis] * s_batch, axis=1)
        if tails == 2:
            count += np.sum(np.abs(null_means) >= np.abs(obs_mean), axis=0)
        else:
            count += np.sum(null_means >= obs_mean, axis=0)

    return count / n_flips


def sign_flip_cluster_1d(fold_values, chance, p_thresh=0.05,
                         cluster_alpha=0.05, tails=1):
    """Sign-flip cluster correction for 1-D (time) data.

    Uses the one-sample t-statistic at each time point for cluster forming,
    and cluster mass (sum of |t|) as the cluster-level statistic.  The null
    distribution of maximum cluster mass is built from exhaustive (or
    sampled) sign-flips.

    Parameters
    ----------
    fold_values : ndarray, shape (n_folds, n_time)
    chance : float
    p_thresh : float
        Cluster-forming threshold (converted to a t-critical value).
    cluster_alpha : float
        Cluster-level significance threshold.
    tails : {1, 2}

    Returns
    -------
    mask : ndarray, shape (n_time,), dtype bool
    p_corrected : ndarray, shape (n_time,)
    """
    from scipy.ndimage import label as nd_label
    from scipy.stats import t as t_dist

    centered = np.asarray(fold_values, dtype=float) - chance
    n_folds, n_time = centered.shape
    t_crit = t_dist.ppf(1 - p_thresh, df=n_folds - 1)
    signs_all = _generate_sign_flips(n_folds)  # (n_flips, n_folds)
    n_flips = signs_all.shape[0]
    sqrt_n = np.sqrt(n_folds)

    def _t_stat_batch(data_3d):
        """Vectorized t-stat: (batch, n_folds, n_time) -> (batch, n_time)."""
        m = np.mean(data_3d, axis=1)
        se = np.std(data_3d, axis=1, ddof=1) / sqrt_n
        se = np.maximum(se, 1e-12)
        return m / se

    def _clusters(t_vals):
        """Return list of (start, end) and list of cluster masses."""
        if tails == 1:
            sig = t_vals > t_crit
        else:
            sig = np.abs(t_vals) > t_crit
        labeled, n_cl = nd_label(sig)
        stats, slices = [], []
        for ci in range(1, n_cl + 1):
            idx = labeled == ci
            stats.append(np.sum(np.abs(t_vals[idx])))
            pos = np.where(idx)[0]
            slices.append((pos[0], pos[-1] + 1))
        return slices, stats

    # Observed t-stats
    obs_t = _t_stat_batch(centered[np.newaxis])[0]  # (n_time,)
    obs_slices, obs_stats = _clusters(obs_t)

    # Vectorized sign-flip: compute all t-stats in one batch
    # all_flipped: (n_flips, n_folds, n_time)
    all_flipped = centered[np.newaxis] * signs_all[:, :, np.newaxis]
    # all_t: (n_flips, n_time)
    all_t = _t_stat_batch(all_flipped)
    del all_flipped

    # Cluster extraction still needs a loop (nd_label is not vectorizable)
    null_max = np.zeros(n_flips)
    for i in range(n_flips):
        _, null_stats = _clusters(all_t[i])
        null_max[i] = max(null_stats) if null_stats else 0.0
    del all_t

    # Assign cluster-level p-values
    mask = np.zeros(n_time, dtype=bool)
    p_corrected = np.ones(n_time)
    for ci, (start, end) in enumerate(obs_slices):
        p_cl = np.mean(null_max >= obs_stats[ci])
        p_corrected[start:end] = p_cl
        if p_cl <= cluster_alpha:
            mask[start:end] = True

    return mask, p_corrected


# ---------------------------------------------------------------------------
# Permutation-based pattern significance (label-permutation null)
# ---------------------------------------------------------------------------
#
# Method aligned with the whole-window Haufe approach: extract the observed
# spatial pattern, build a null distribution of patterns by re-fitting the same
# pipeline on shuffled labels, and cluster-correct the observed pattern against
# that null over channel x time.  Unlike the sign-flip / cross-fold t-test, this
# tests the correct null (X independent of y) and re-runs the *entire* pipeline
# (incl. any train-fold channel selection) under the null, so all nuisance
# structure is matched between observed and permuted statistics.
#
# Implementation deliberately reuses the existing pipeline machinery
# (``sample_fold`` feature-mixup NaN imputation, ``clone``, MNE inverse-transform
# extraction), so the observed patterns use the same estimand as those returned by
# ``decode_cv(..., use_pattern=True)``.

def _cv_fold_patterns(X, y, cv, decoder):
    """Per-fold Haufe patterns for one label vector.

    Mirrors the observed pass of :func:`decode_cv` exactly (same ``sample_fold``
    imputation and ``get_coef`` extraction), so callers get patterns comparable
    to ``decode_cv(..., use_pattern=True)``.

    Returns
    -------
    patterns : ndarray, shape (n_folds, n_channels, n_times)
    """
    splits = list(cv.split(X, y))
    if not splits:
        raise ValueError("CV splitter produced no splits")
    patterns = []
    for tr, te in splits:
        dec = clone(decoder)
        X_train, X_test, y_train, y_test = sample_fold(X, y, tr, te)
        fit_checked(dec, X_train, y_train)
        patterns.append(get_coef(dec, "patterns_", inverse_transform=True))
        del dec, X_train, X_test, y_train, y_test
    return np.stack(patterns)


def cv_mean_pattern(X, y, cv, decoder, random_state=42):
    """Observed Haufe pattern averaged across CV folds.

    Parameters
    ----------
    X : ndarray, shape (n_epochs, n_channels, n_times)
    y : ndarray, shape (n_epochs,)
    cv : cross-validation splitter
    decoder : sklearn pipeline
        Must wrap a linear model in ``LinearModel`` so ``get_coef`` works.
    random_state : int
        Accepted for signature parity; ``sample_fold`` seeds its own imputation.

    Returns
    -------
    pattern : ndarray, shape (n_channels, n_times)
        Cross-fold mean of the per-fold Haufe patterns.
    """
    return _cv_fold_patterns(X, y, cv, decoder).mean(axis=0)


def wholewindow_pattern_null(X, y, cv, decoder, n_permutations=500, n_jobs=-1,
                             random_state=42):
    """Label-permutation null distribution of the cross-fold mean pattern.

    Each permutation shuffles ``y`` once, re-runs the full CV (re-fitting the
    whole pipeline on the shuffled labels), and averages the per-fold Haufe
    patterns.  The observed statistic to compare against this null is
    :func:`cv_mean_pattern` (or ``pattern_obs.mean(axis=0)`` from
    :func:`decode_cv`).

    Parameters
    ----------
    X, y, cv, decoder : see :func:`cv_mean_pattern`.
    n_permutations : int
        Number of label shuffles (default 500).
    n_jobs : int
        Parallel jobs across permutations.
    random_state : int
        Seed for the per-permutation shuffles (reproducible).

    Returns
    -------
    perm_pattern : ndarray, shape (n_permutations, n_channels, n_times)
    """
    rng = np.random.RandomState(random_state)
    seeds = rng.randint(0, 2**31 - 1, size=n_permutations)

    def one_perm(seed):
        r = np.random.RandomState(seed)
        y_perm = y.copy()
        r.shuffle(y_perm)
        return _cv_fold_patterns(X, y_perm, cv, decoder).mean(axis=0)

    perms = Parallel(n_jobs=n_jobs)(
        delayed(one_perm)(s) for s in tqdm(seeds, desc="Pattern permutations")
    )
    return np.stack(perms)


def cv_pattern_resolved(X, y, cv, decoder, win_starts, window_samples):
    """Cross-fold mean Haufe pattern per sliding window for one label vector.

    The time-resolved analogue of :func:`cv_accuracy_resolved`: pass a *shuffled*
    ``y`` to obtain one draw from the per-window pattern null.  Reusing the same
    shuffled ``y`` across all windows (as the caller does) keeps the null
    consistent with the accuracy null built by ``cv_accuracy_resolved``.

    Parameters
    ----------
    X : ndarray, shape (n_epochs, n_channels, n_times)
    y : ndarray, shape (n_epochs,)
    cv : cross-validation splitter
    decoder : sklearn pipeline (must wrap ``LinearModel``)
    win_starts : sequence[int]
        Start sample index of each sliding window.
    window_samples : int
        Window length in samples.

    Returns
    -------
    patterns : ndarray, shape (n_windows, n_channels, window_samples)
    """
    n_channels = X.shape[1]
    out = np.empty((len(win_starts), n_channels, window_samples), dtype=float)
    for t_idx, start in enumerate(win_starts):
        Xw = X[..., start:start + window_samples]
        out[t_idx] = _cv_fold_patterns(Xw, y, cv, decoder).mean(axis=0)
    return out


def pattern_ct_cluster_correction(pattern, perm_pattern, cluster_forming_p=0.10,
                                  cluster_alpha=0.05, tails=2):
    """Channel x time cluster correction of a pattern against a permutation null.

    Standardises each ``(channel, time)`` point against the empirical
    label-permutation null (``z = (obs - null_mean) / null_std``), groups
    suprathreshold points into clusters, and compares each cluster's MASS
    (``sum |z|``) to the null distribution of the maximum cluster mass built from
    the permutations themselves.  Using mass (not extent) prevents a broad,
    weakly-suprathreshold region from being flagged purely by area — the same
    convention as :func:`permutation_cluster_1d` and the 2-D ``cross_decoder``
    test.

    Clusters are formed **along the time axis only**: channels in the pooled
    cross-subject montage have no spatial adjacency, so points are never merged
    across channels (that would depend on the arbitrary channel ordering).  The
    channel dimension still enters family-wise error control through the global
    maximum-mass null.

    Parameters
    ----------
    pattern : ndarray, shape (n_channels, n_times)
        Observed statistic (e.g. cross-fold mean Haufe pattern).
    perm_pattern : ndarray, shape (n_permutations, n_channels, n_times)
        Label-permutation null from :func:`wholewindow_pattern_null` /
        :func:`cv_pattern_resolved`.
    cluster_forming_p : float
        Cluster-forming threshold (converted to a z-critical value).
    cluster_alpha : float
        Cluster-level significance threshold.
    tails : {1, 2}
        1 = one-tailed (H1: pattern > 0), 2 = two-tailed (default; pattern sign
        is arbitrary under the null).

    Returns
    -------
    mask : ndarray, shape (n_channels, n_times), dtype bool
    p_values : ndarray, shape (n_channels, n_times)
        Cluster-level (whole-cluster) p-values; points outside any suprathreshold
        cluster are 1.0.
    """
    return pattern_cluster_family(
        pattern, perm_pattern, cluster_forming_p=cluster_forming_p,
        cluster_alpha=cluster_alpha, tails=tails,
    )


# ---------------------------------------------------------------------------
# Unified windowed permutation decoding (accuracy + pattern, one batch)
# ---------------------------------------------------------------------------
#
# Single entry point shared by the whole-window and sliding-window drivers.  A
# whole-window analysis is just the special case of one full-width window
# (``win_starts=[0]``, ``window_samples=n_times``).
#
# Accuracy significance is ALWAYS permutation-based (shuffle all labels, re-run
# the whole CV; Ojala & Garriga 2010 / Combrisson & Jerbi 2015).  Pattern
# significance is selectable via ``pattern_inference``:
#   - "permutation" (default): the SAME shuffled labels used for accuracy also
#     yield a cv-mean pattern per permutation, so accuracy and the pattern null
#     come from the *same re-fits* (no second permutation pass); the observed
#     pattern is cluster-corrected over channel x time against that null.
#   - "signflip": the permutation batch computes accuracy only; the pattern is
#     tested with the cross-fold sign-flip test on the observed per-fold patterns.

def _cv_one_window(Xw, y, cv, decoder, scorer, want_pattern,
                   allow_nonconvergence=False):
    """Per-fold accuracy (and optionally pattern) for a single window.

    Mirrors ``decode_cv``'s observed pass (same ``sample_fold`` imputation and
    ``get_coef`` extraction) so results are identical to the existing paths.

    Returns
    -------
    acc : ndarray, shape (n_folds,)
    pat : ndarray, shape (n_folds, n_channels, window_samples) or None
    nonconverged : int
        Number of fold fits that emitted ``ConvergenceWarning``. Always zero
        for the strict observed path because such a warning raises there.
    """
    splits = list(cv.split(Xw, y))
    if not splits:
        raise ValueError("CV splitter produced no splits")
    accs, pats = [], ([] if want_pattern else None)
    nonconverged = 0
    for tr, te in splits:
        dec = clone(decoder)
        X_train, X_test, y_train, y_test = sample_fold(Xw, y, tr, te)
        fit_checked(
            dec, X_train, y_train,
            allow_nonconvergence=allow_nonconvergence,
        )
        nonconverged += int(dec.lexical_pipeline_nonconverged_)
        accs.append(scorer(dec, X_test, y_test))
        if want_pattern:
            pats.append(get_coef(dec, "patterns_", inverse_transform=True))
        del dec, X_train, X_test, y_train, y_test
    return (np.asarray(accs), (np.stack(pats) if want_pattern else None),
            nonconverged)


def decode_windowed_permutation(
    X, y, cv, decoder, win_starts, window_samples, *,
    n_permutations=200, n_jobs=-1, scoring="accuracy",
    use_pattern=True, pattern_inference="permutation",
    cluster_forming_p=0.10, cluster_alpha=0.05,
    acc_cluster_forming_p=0.05, acc_cluster_alpha=0.05, acc_tails=1,
    random_state=42,
    return_diagnostics=False,
):
    """Unified permutation decoding over one or more sliding windows.

    Runs a single observed CV pass and a single label-permutation batch, then
    derives accuracy and (optionally) pattern significance from them.  Both the
    whole-window and sliding-window drivers call this: pass a single full-width
    window (``win_starts=[0]``, ``window_samples=X.shape[-1]``) for whole-window.

    Parameters
    ----------
    X : ndarray, shape (n_epochs, n_channels, n_times)
    y : ndarray, shape (n_epochs,)
    cv : cross-validation splitter
    decoder : sklearn pipeline
        Must wrap an MNE ``LinearModel`` when use_pattern is True.
    win_starts : sequence[int]
        Start sample index of each window.
    window_samples : int
        Window length in samples.
    n_permutations : int
        Number of whole-label shuffles for the null (default 200).
    n_jobs : int
        Parallel jobs (observed windows and permutations run in parallel phases).
    scoring : str
        sklearn scorer name (default "accuracy").
    use_pattern : bool
        Extract spatial patterns and test their significance (default True).
    pattern_inference : {"permutation", "signflip"}
        Pattern significance method (default "permutation").  Ignored when
        ``use_pattern`` is False.
    cluster_forming_p, cluster_alpha : float
        Channel x time cluster thresholds for the pattern permutation test.
    acc_cluster_forming_p, acc_cluster_alpha, acc_tails : float, float, int
        1-D (time) cluster thresholds for accuracy (only when > 1 window).
    random_state : int
        Seed for the shuffled labels.
    return_diagnostics : bool
        Also return observed iteration-limit masks and per-permutation counts.
        False preserves the existing model-fitting behavior and return keys;
        ``null_accuracy`` is always added without changing the calculation.

    Returns
    -------
    dict with keys:
        null_accuracy : (n_permutations, n_windows) full empirical accuracy null
        accuracies    : (n_folds, n_windows) observed per-fold accuracy
        acc_p_value   : float, global permutation p-value on the mean accuracy
                        (the natural whole-window statistic; well-defined for any
                        number of windows)
        acc_mask      : (n_windows,) bool          [only when n_windows > 1]
        acc_p_corrected : (n_windows,) float       [only when n_windows > 1]
        pattern_obs   : (n_folds, n_windows, n_channels, window_samples)  [use_pattern]
        pattern_mask  : (n_windows, n_channels, window_samples) bool       [use_pattern]
        pattern_pvalue: (n_windows, n_channels, window_samples) float      [use_pattern]
        perm_nonconverged : (n_permutations, n_windows) integer fold counts
    """
    if use_pattern and pattern_inference != "permutation":
        raise ValueError(
            f"pattern_inference must be 'permutation' or 'signflip', "
            f"got {pattern_inference!r}"
        )
    scorer = get_scorer(scoring)
    win_starts = list(win_starts)
    n_windows = len(win_starts)
    n_channels = X.shape[1]
    want_perm_pattern = use_pattern and pattern_inference == "permutation"

    # ---- observed pass (per-fold accuracy + pattern), parallel over windows ----
    obs = Parallel(n_jobs=n_jobs)(
        delayed(_cv_one_window)(
            X[..., s:s + window_samples], y, cv, decoder, scorer, use_pattern,
            return_diagnostics,
        )
        for s in win_starts
    )
    acc_folds = np.stack([a for a, _, _ in obs], axis=1)       # (F, W)
    pat_folds = (np.stack([p for _, p, _ in obs], axis=1)       # (F, W, C, win)
                 if use_pattern else None)

    # ---- one permutation batch (shared shuffles for accuracy + pattern) ----
    rng = np.random.RandomState(random_state)
    perm_labels = [rng.permutation(y) for _ in range(n_permutations)]

    def _one_perm(y_perm):
        accs = np.empty(n_windows)
        pats = np.empty((n_windows, n_channels, window_samples), dtype=np.float32) \
            if want_perm_pattern else None
        nonconverged = np.zeros(n_windows, dtype=np.int16)
        for t_idx, s in enumerate(win_starts):
            a, p, p_nonconverged = _cv_one_window(
                X[..., s:s + window_samples], y_perm, cv, decoder, scorer,
                want_perm_pattern, allow_nonconvergence=True,
            )
            accs[t_idx] = a.mean()
            if want_perm_pattern:
                pats[t_idx] = p.mean(axis=0)
            nonconverged[t_idx] = p_nonconverged
        return accs, pats, nonconverged

    perm = Parallel(n_jobs=n_jobs)(delayed(_one_perm)(yp) for yp in perm_labels)
    perm_acc = np.stack([a for a, _, _ in perm])               # (P, W)
    perm_pattern = (np.stack([p for _, p, _ in perm])          # (P, W, C, win)
                    if want_perm_pattern else None)
    perm_nonconverged = np.stack([n for _, _, n in perm])      # (P, W), fold counts
    n_nonconverged = int(perm_nonconverged.sum())
    if n_nonconverged:
        logger.warning(
            "%d/%d permutation-null fold fits reached the estimator iteration "
            "cap; retained by policy and recorded in perm_nonconverged",
            n_nonconverged, n_permutations * n_windows * cv.get_n_splits(X, y),
        )

    del perm
    out = {
        "accuracies": acc_folds,
        "perm_accuracy": perm_acc,
        "perm_nonconverged": perm_nonconverged,
    }

    # ---- accuracy significance (always permutation) ----
    obs_acc = acc_folds.mean(axis=0)                           # (W,)
    out["acc_p_value"] = float(
        (1.0 + np.sum(perm_acc.mean(axis=1) >= obs_acc.mean()))
        / (n_permutations + 1.0)
    )
    if n_windows > 1:
        acc_mask, acc_p_corrected = permutation_cluster_1d(
            obs_acc, perm_acc, p_thresh=acc_cluster_forming_p,
            cluster_alpha=acc_cluster_alpha, tails=acc_tails,
        )
        out["acc_mask"] = acc_mask
        out["acc_p_corrected"] = acc_p_corrected

    # ---- pattern significance (permutation or sign-flip) ----
    if use_pattern:
        out["pattern_obs"] = pat_folds
        if pattern_inference == "permutation":
            pattern_mask, pattern_pvalue = pattern_cluster_family(
                pat_folds.mean(axis=0), perm_pattern,
                cluster_forming_p=cluster_forming_p,
                cluster_alpha=cluster_alpha, tails=2,
            )
            out["perm_pattern"] = perm_pattern
        else:
            raise ValueError("Overlapping CV folds are not independent sign-flip samples; use permutation")
        out["pattern_pvalue"] = pattern_pvalue
        out["pattern_mask"] = pattern_mask

    return out
