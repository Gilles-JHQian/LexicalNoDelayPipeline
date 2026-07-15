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


def _dir_channel_clusters(z, zthr, sign):
    """Contiguous runs of a 1-D trace exceeding zthr in direction ``sign``.

    ``sign``=+1 finds positive clusters (z>zthr), ``sign``=-1 negative (z<-zthr).
    Mass = sum of ``sign*z`` over the run (always positive). -> list of (i,j,mass).
    """
    sz = sign * np.asarray(z)
    supra = sz > zthr
    out = []
    i, L = 0, sz.shape[0]
    while i < L:
        if supra[i]:
            j = i
            while j < L and supra[j]:
                j += 1
            out.append((i, j, float(sz[i:j].sum())))
            i = j
        else:
            i += 1
    return out


def cluster_vs_null_directional(obs, null, times, p_thresh=0.05, cluster_alpha=0.05):
    """Per-channel DIRECTIONAL (one-sided) cluster test of a kernel vs a refit null.

    Like :func:`cluster_vs_null` but forms positive (z>+zthr) and negative
    (z<-zthr) clusters SEPARATELY, each tested against the permutation null's max
    cluster mass in that same direction. ``p_thresh`` is the ONE-sided
    cluster-forming threshold, so zthr = Phi^-1(1 - p_thresh) (1.645 at 0.05).
    Appropriate when the two signs are two distinct effects (Nonword>Word vs
    Word>Nonword) analysed separately: a channel's sign then comes from WHICH
    direction is significant, not from the peak amplitude, so it is not circular.
    Retains the max-cluster-mass correction (per direction), so unlike a raw
    per-lag threshold it does not flood with noise.

    Returns
    -------
    dict:
      mask, mask_pos, mask_neg : (n_ch, n_lags) bool   lags in a sig cluster.
      sig_ch, sig_pos, sig_neg : (n_ch,) bool
      cluster_p, cluster_p_pos, cluster_p_neg : (n_ch,)
      pvals : (n_ch, n_lags)   per-lag two-sided permutation p.
      z : (n_ch, n_lags)
    """
    obs = np.asarray(obs, float)
    null = np.asarray(null, float)
    n_perm, n_ch, L = null.shape
    zthr = stats.norm.ppf(1 - p_thresh)  # ONE-sided cluster-forming threshold

    mu = null.mean(0)
    sd = null.std(0)
    sd[sd == 0] = np.inf
    z_obs = (obs - mu) / sd

    absdev_obs = np.abs(obs - mu)
    pvals = (np.abs(null - mu[None]) >= absdev_obs[None]).mean(0)

    # Per-channel null distribution of max cluster mass, per direction.
    null_max = {+1: np.zeros((n_perm, n_ch)), -1: np.zeros((n_perm, n_ch))}
    for p in range(n_perm):
        zp = (null[p] - mu) / sd
        for c in range(n_ch):
            for sgn in (+1, -1):
                cl = _dir_channel_clusters(zp[c], zthr, sgn)
                null_max[sgn][p, c] = max((m for _, _, m in cl), default=0.0)

    out = {}
    for sgn, tag in ((+1, "pos"), (-1, "neg")):
        mask = np.zeros((n_ch, L), bool)
        cluster_p = np.full(n_ch, np.nan)
        for c in range(n_ch):
            best = np.inf
            for (i, j, mass) in _dir_channel_clusters(z_obs[c], zthr, sgn):
                pv = float((null_max[sgn][:, c] >= mass).mean())
                if pv < cluster_alpha:
                    mask[c, i:j] = True
                best = min(best, pv)
            cluster_p[c] = best if np.isfinite(best) else np.nan
        out[f"mask_{tag}"] = mask
        out[f"sig_{tag}"] = mask.any(1)
        out[f"cluster_p_{tag}"] = cluster_p

    mask = out["mask_pos"] | out["mask_neg"]
    sig_ch = mask.any(1)
    # min over directions, nan-safe (channels sig in neither stay nan, no warning).
    cp = np.stack([out["cluster_p_pos"], out["cluster_p_neg"]])
    cluster_p = np.where(np.isnan(cp), np.inf, cp).min(axis=0)
    cluster_p[~np.isfinite(cluster_p)] = np.nan
    logger.info("cluster_vs_null_directional: %d +ch, %d -ch, %d any (perm=%d, 1-sided p<%.3f)",
                int(out["sig_pos"].sum()), int(out["sig_neg"].sum()),
                int(sig_ch.sum()), n_perm, p_thresh)
    return {"mask": mask, "sig_ch": sig_ch, "cluster_p": cluster_p,
            "pvals": pvals, "z": z_obs, **out}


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
