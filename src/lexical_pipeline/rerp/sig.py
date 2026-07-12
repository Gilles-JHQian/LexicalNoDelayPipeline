"""Per-electrode significance for rERP kernels via label-permutation refits.

The analogue of the lab's per-channel cluster-permutation pipeline
(``time_perm_diff``), but on a GLM coefficient instead of a trial average: the
lexicality labels are permuted, the rERP is refit, and each permutation yields a
null kernel. :func:`cluster_vs_null` then tests, per channel, whether the observed
target kernel (``up_lex`` / ``off_lex``) departs from that null in a
temporally-contiguous cluster (cluster-corrected over lags), giving a per-channel
mask + cluster p-value and the list of significant electrodes.

The refit loop lives in the driver (needs the task's design); this module holds
the dataset-agnostic statistic.
"""
import logging

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)


def _channel_clusters(z, zthr):
    """Contiguous supra-threshold runs of a 1-D |z| trace -> list of (i, j, mass)."""
    supra = np.abs(z) > zthr
    out = []
    i, L = 0, z.shape[0]
    while i < L:
        if supra[i]:
            j = i
            while j < L and supra[j]:
                j += 1
            out.append((i, j, float(np.abs(z[i:j]).sum())))
            i = j
        else:
            i += 1
    return out


def cluster_vs_null(obs, null, times, p_thresh=0.05, cluster_alpha=0.05):
    """Per-channel cluster test of an observed kernel against a refit null.

    Parameters
    ----------
    obs : np.ndarray (n_ch, n_lags)      observed target kernel.
    null : np.ndarray (n_perm, n_ch, n_lags)  permutation (refit) kernels.
    times : np.ndarray (n_lags,)
    p_thresh : float     cluster-forming per-lag threshold (two-sided).
    cluster_alpha : float  cluster-level significance.

    Returns
    -------
    dict:
      mask : (n_ch, n_lags) bool   lags in a significant cluster.
      cluster_p : (n_ch,)          smallest cluster p per channel (nan if none).
      sig_ch : (n_ch,) bool        channel has any significant cluster.
      z : (n_ch, n_lags)           standardized observed kernel.
    """
    obs = np.asarray(obs, float)
    null = np.asarray(null, float)
    n_perm, n_ch, L = null.shape
    zthr = stats.norm.ppf(1 - p_thresh / 2.0)

    mu = null.mean(0)
    sd = null.std(0)
    sd[sd == 0] = np.inf
    z_obs = (obs - mu) / sd

    # Per-lag uncorrected two-sided permutation p (matches the lab's per-channel
    # x time ``pvals``): fraction of permutations at least as extreme.
    absdev_obs = np.abs(obs - mu)
    pvals = (np.abs(null - mu[None]) >= absdev_obs[None]).mean(0)

    # Per-channel null distribution of max cluster mass (each perm standardized
    # against the same null moments).
    null_max = np.zeros((n_perm, n_ch))
    for p in range(n_perm):
        zp = (null[p] - mu) / sd
        for c in range(n_ch):
            cl = _channel_clusters(zp[c], zthr)
            null_max[p, c] = max((m for _, _, m in cl), default=0.0)

    mask = np.zeros((n_ch, L), bool)
    cluster_p = np.full(n_ch, np.nan)
    for c in range(n_ch):
        best = np.inf
        for (i, j, mass) in _channel_clusters(z_obs[c], zthr):
            pv = float((null_max[:, c] >= mass).mean())
            if pv < cluster_alpha:
                mask[c, i:j] = True
            if pv < best:
                best = pv
        cluster_p[c] = best if np.isfinite(best) else np.nan
    sig_ch = mask.any(1)
    logger.info("cluster_vs_null: %d/%d channels significant (perm=%d)",
                int(sig_ch.sum()), n_ch, n_perm)
    return {"mask": mask, "pvals": pvals, "cluster_p": cluster_p,
            "sig_ch": sig_ch, "z": z_obs}
