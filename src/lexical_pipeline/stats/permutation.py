"""Permutation scaffolding: within-group shuffles and p-value assembly.

The permutation machinery already in this package is all fold-level: sign flips
over cross-validation folds (``decoding.decoder``, ``rerp.group``) or a whole-pool
label shuffle. Trial-level designs with a subject (or session, or block) factor
need a different exchangeability unit -- the labels may only be permuted *within*
each group, or the shuffle destroys the between-group structure the design is
conditioning on and the null is no longer the right one.

This module supplies the index generator and the p-value assembly only. Fitting
whatever model consumes those indices belongs to the analysis that owns the
model, not here.
"""
import logging

import numpy as np

logger = logging.getLogger(__name__)


def within_group_permutation_indices(groups, n_perm, *, random_state=None,
                                     exclude_identity=True, max_tries=20):
    """Permutation indices that shuffle only within each group level.

    Parameters
    ----------
    groups : array_like, shape (n,)
        Group label per observation. Any hashable dtype.
    n_perm : int
        Number of permutations.
    random_state : int, np.random.Generator, optional
    exclude_identity : bool
        Redraw a permutation that leaves every observation in place. With more
        than a handful of observations this never fires; it matters for tiny
        groups, where the identity is a real possibility and including it biases
        the null toward the observed statistic.
    max_tries : int
        Redraw budget per permutation before giving up and accepting the draw
        (which happens only when every group has size 1, i.e. no shuffle exists).

    Returns
    -------
    np.ndarray, shape (n_perm, n), int
        ``idx[b]`` is a permutation of ``arange(n)`` that stays within groups;
        use it as ``y[idx[b]]``.
    """
    groups = np.asarray(groups)
    rng = np.random.default_rng(random_state)
    n = groups.size
    _, inverse = np.unique(groups, return_inverse=True)
    blocks = [np.flatnonzero(inverse == g) for g in range(inverse.max() + 1)]
    shuffleable = any(b.size > 1 for b in blocks)

    out = np.empty((int(n_perm), n), dtype=np.int64)
    for b in range(int(n_perm)):
        for _ in range(max_tries):
            idx = np.arange(n)
            for block in blocks:
                idx[block] = rng.permutation(block)
            if not exclude_identity or not shuffleable or np.any(idx != np.arange(n)):
                break
        out[b] = idx
    logger.info("within_group_permutation_indices: %d perms over %d groups, n=%d",
                n_perm, len(blocks), n)
    return out


def permutation_pvalue(obs, null, *, alternative='two-sided'):
    """Empirical p-value with the ``(r + 1) / (B + 1)`` correction.

    Adding the observed statistic to the null is not a cosmetic adjustment: it is
    what keeps the test valid (Phipson & Smyth 2010). Without it the estimator
    can return exactly 0, which is never a correct statement about a finite
    permutation set.

    Parameters
    ----------
    obs : float
    null : array_like, shape (n_perm,)
        Null draws of the same statistic. Non-finite draws (failed refits) are
        dropped and counted.
    alternative : {'two-sided', 'greater', 'less'}

    Returns
    -------
    dict
        ``p``, ``n_perm`` (finite draws used), ``n_failed``, ``null_mean``,
        ``null_sd``, ``z``.
    """
    null = np.asarray(null, dtype=float).ravel()
    finite = np.isfinite(null)
    n_failed = int((~finite).sum())
    null = null[finite]
    n = null.size
    if n == 0:
        return {'p': np.nan, 'n_perm': 0, 'n_failed': n_failed,
                'null_mean': np.nan, 'null_sd': np.nan, 'z': np.nan}
    if alternative == 'two-sided':
        r = int(np.sum(np.abs(null) >= abs(obs)))
    elif alternative == 'greater':
        r = int(np.sum(null >= obs))
    elif alternative == 'less':
        r = int(np.sum(null <= obs))
    else:
        raise ValueError(
            f"alternative must be 'two-sided', 'greater' or 'less', got {alternative!r}"
        )
    mean = float(np.mean(null))
    sd = float(np.std(null, ddof=1)) if n > 1 else np.nan
    z = (obs - mean) / sd if sd and np.isfinite(sd) and sd > 0 else np.nan
    return {'p': (r + 1) / (n + 1), 'n_perm': n, 'n_failed': n_failed,
            'null_mean': mean, 'null_sd': sd, 'z': z}


def benjamini_hochberg(pvalues, alpha=0.05):
    """Benjamini-Hochberg step-up FDR control.

    Returns
    -------
    dict
        ``reject`` (bool array), ``qvalues`` (adjusted p-values, monotone).
    """
    p = np.asarray(pvalues, dtype=float)
    finite = np.isfinite(p)
    q = np.full(p.shape, np.nan)
    reject = np.zeros(p.shape, dtype=bool)
    vals = p[finite]
    m = vals.size
    if m == 0:
        return {'reject': reject, 'qvalues': q}
    order = np.argsort(vals)
    ranked = vals[order]
    adj = ranked * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    q_sorted = np.empty(m)
    q_sorted[order] = adj
    q[finite] = q_sorted
    reject[finite] = q_sorted <= alpha
    return {'reject': reject, 'qvalues': q}
