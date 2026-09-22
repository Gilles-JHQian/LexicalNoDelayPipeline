"""Group-level aggregation + cluster significance for the rERP target kernels.

Pools the per-subject target kernels (``up_lex`` / ``off_lex``) across channels
(or, optionally, across subjects after per-subject channel averaging) and runs a
one-sample sign-flip cluster-permutation test vs 0 over the lag axis. This asks
"is there a consistent UP-locked (resp. offset-locked) lexical kernel across the
population" while controlling the multiple comparisons along lag.

The sign-flip null is the correct exchangeability for a one-sample (vs 0) test:
under H0 each sample's kernel is sign-symmetric, so flipping signs regenerates
the null. Cluster mass = sum |t| over contiguous supra-threshold lags; the
cluster p-value compares observed mass to the permuted max-cluster-mass null
(so it is family-wise controlled across lags).
"""
import logging

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)


def sign_flip_cluster(data, times, n_perm=2000, p_thresh=0.05, seed=0,
                      return_null=False):
    """One-sample sign-flip cluster-permutation test vs 0 over the lag axis.

    Parameters
    ----------
    data : np.ndarray (n_samples, n_lags)
        One kernel per sample (sample = channel, or subject-averaged kernel).
    times : np.ndarray (n_lags,)
    n_perm : int          number of sign-flip permutations.
    p_thresh : float      cluster-forming per-lag threshold (two-sided).
    seed : int            RNG seed (deterministic).
    return_null : bool    Include the exact null maximum cluster masses.

    Returns
    -------
    dict with keys:
      t_obs : (n_lags,)     one-sample t across samples.
      sig_mask : (n_lags,) bool   lags in a family-wise-significant cluster.
      clusters : list of (start_idx, stop_idx, mass, p_value).
    """
    data = np.asarray(data, float)
    n, L = data.shape
    df = n - 1
    t_crit = stats.t.ppf(1 - p_thresh / 2.0, df)

    def _t(x):
        m = x.mean(0)
        s = x.std(0, ddof=1)
        s[s == 0] = np.inf
        return m / (s / np.sqrt(n))

    def _clusters(t):
        supra = np.abs(t) > t_crit
        out = []
        i = 0
        while i < L:
            if supra[i]:
                j = i
                while j < L and supra[j]:
                    j += 1
                out.append((i, j, float(np.abs(t[i:j]).sum())))
                i = j
            else:
                i += 1
        return out

    t_obs = _t(data)
    obs = _clusters(t_obs)

    rng = np.random.default_rng(seed)
    null_max = np.empty(n_perm)
    for p in range(n_perm):
        signs = rng.choice([-1.0, 1.0], size=(n, 1))
        cl = _clusters(_t(data * signs))
        null_max[p] = max((c[2] for c in cl), default=0.0)

    clusters = []
    sig_mask = np.zeros(L, bool)
    for (i, j, mass) in obs:
        pval = float((null_max >= mass).mean())
        clusters.append((i, j, mass, pval))
        if pval < p_thresh:
            sig_mask[i:j] = True
    clusters.sort(key=lambda c: c[3])
    logger.info("sign_flip_cluster: n=%d, %d observed clusters, %d significant",
                n, len(obs), int(any(c[3] < p_thresh for c in clusters)))
    result = {"t_obs": t_obs, "sig_mask": sig_mask, "clusters": clusters,
              "times": np.asarray(times)}
    if return_null:
        result["null_max"] = null_max
    return result


def pool_channels(kernels_by_subject):
    """Stack per-subject (n_ch_i, n_lags) target kernels -> (n_total_ch, n_lags)."""
    return np.concatenate([np.asarray(k) for k in kernels_by_subject], axis=0)


def average_subjects(kernels_by_subject):
    """Per-subject channel-mean -> (n_subjects, n_lags) for a subject-level test."""
    return np.stack([np.asarray(k).mean(0) for k in kernels_by_subject], axis=0)


def group_target_test(kernels_by_subject, times, level="channel", **kwargs):
    """Sign-flip cluster test on a target kernel, pooled by channel or subject.

    Parameters
    ----------
    kernels_by_subject : list of np.ndarray (n_ch_i, n_lags)
        Each subject's per-channel target kernel (same lag axis).
    times : np.ndarray (n_lags,)
    level : {"channel", "subject"}
        "channel" pools all channels across subjects (more power; the iEEG
        convention). "subject" averages channels within subject first, then tests
        across the n_subjects kernels (conservative, subject as unit).
    **kwargs : forwarded to :func:`sign_flip_cluster`.
    """
    if level == "channel":
        data = pool_channels(kernels_by_subject)
    elif level == "subject":
        data = average_subjects(kernels_by_subject)
    else:
        raise ValueError(f"level must be 'channel' or 'subject', got {level!r}")
    logger.info("group_target_test[%s]: %d samples x %d lags",
                level, data.shape[0], data.shape[1])
    return sign_flip_cluster(data, times, **kwargs)
