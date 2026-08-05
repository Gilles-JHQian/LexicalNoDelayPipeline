"""Put two decompositions' components into correspondence (dataset-agnostic).

A decomposition fitted separately on each subject returns its components in an
arbitrary order, so nothing can be compared across subjects until they are
matched to a common reference. The only matcher in this codebase before now was
a greedy one, and greedy is not merely suboptimal here: it takes the best
available pair at each step, so a single strong-but-wrong pairing early on can
force two later components into a swap that a globally optimal assignment would
have avoided.

:func:`match_components` uses ``scipy.optimize.linear_sum_assignment`` (Hungarian)
for the globally optimal one-to-one assignment, and returns the greedy result
alongside. Where the two disagree, the subject's components were ambiguous --
which is free diagnostic information, not an inconvenience.

**Match the temporal factors, not the spatial ones.** Two subjects' spatial
loadings live on different electrodes and are not comparable at all; even
restricted to shared rows, agreement between them is a consequence of temporal
agreement rather than independent evidence for it.

**A fixed similarity threshold is not defensible on its own.** Any two smooth
non-negative curves have a high cosine, and the value that is "high" depends on
how many rows the fit had. The similarity a subject *should* reach is what an
equally sized random sample of rows reaches; see :func:`similarity_null_pvalue`,
which turns a null distribution into a per-component p-value.
"""
import itertools
import logging

import numpy as np
from scipy.optimize import linear_sum_assignment

logger = logging.getLogger(__name__)


def cosine_similarity_matrix(A, B):
    """Row-wise cosine similarity, ``(n_rows_A, n_rows_B)``.

    Rows are renormalized defensively. For factors coming out of
    ``normalize_nmf_factors`` the H rows are already unit-L2 -- so the cosine is
    a plain inner product -- but a caller passing raw factors should still get
    the cosine.
    """
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    if A.ndim != 2 or B.ndim != 2 or A.shape[1] != B.shape[1]:
        raise ValueError(f"shape mismatch: {A.shape} vs {B.shape}")
    na = np.linalg.norm(A, axis=1, keepdims=True)
    nb = np.linalg.norm(B, axis=1, keepdims=True)
    A = A / np.where(na > np.finfo(float).eps, na, 1.0)
    B = B / np.where(nb > np.finfo(float).eps, nb, 1.0)
    return A @ B.T


def _greedy_assignment(S):
    """Take the best remaining pair each round (the pre-existing convention)."""
    S = np.array(S, dtype=float, copy=True)
    n_a, n_b = S.shape
    out = np.full(n_a, -1, dtype=int)
    for _ in range(min(n_a, n_b)):
        i, j = np.unravel_index(np.nanargmax(S), S.shape)
        out[i] = j
        S[i, :] = -np.inf
        S[:, j] = -np.inf
    return out


def match_components(H_query, H_reference, *, blocks=None, metric='cosine'):
    """Optimal one-to-one correspondence of *H_query*'s rows to *H_reference*'s.

    Parameters
    ----------
    H_query, H_reference : np.ndarray, shape (k, n_features)
        Temporal factors. NMF factors are non-negative, so unlike PCA there is no
        sign ambiguity and no sign flipping is applied.
    blocks : sequence of slice, optional
        Per-block similarities are reported as a diagnostic (they localize
        *where* a subject diverges), but the **assignment always uses the full
        feature vector**. Assigning per block would let different blocks choose
        different correspondences, which is precisely the ambiguity a
        concatenated design exists to remove.
    metric : {'cosine'}

    Returns
    -------
    dict
        ``assignment`` : (k,) -- ``assignment[i]`` is the reference index that
        query component ``i`` maps to.
        ``inverse`` : (k,) -- the reference-indexed permutation, i.e. the order
        to apply to the query's factors to put them in reference order.
        ``similarity`` : (k, k) full matrix.
        ``matched`` : (k,) similarity of each **reference** component to its
        matched query component.
        ``runner_up_gap`` : (k,) how far the winning pair beats the next
        candidate for that reference component. A 0.98 match that beats its
        runner-up by 0.005 is not a match.
        ``greedy`` / ``greedy_agrees`` : the greedy result and whether it agrees.
        ``by_block`` : (k, n_blocks) matched similarity per block, if *blocks*.
    """
    if metric != 'cosine':
        raise ValueError(f"unsupported metric {metric!r}")
    S = cosine_similarity_matrix(H_query, H_reference)
    k = S.shape[0]
    rows, cols = linear_sum_assignment(-S)
    assignment = np.full(k, -1, dtype=int)
    assignment[rows] = cols

    inverse = np.full(S.shape[1], -1, dtype=int)
    for q, r in enumerate(assignment):
        if r >= 0:
            inverse[r] = q

    matched = np.full(S.shape[1], np.nan)
    gap = np.full(S.shape[1], np.nan)
    for r in range(S.shape[1]):
        q = inverse[r]
        if q < 0:
            continue
        matched[r] = S[q, r]
        others = np.delete(S[:, r], q)
        gap[r] = S[q, r] - np.max(others) if others.size else np.nan

    greedy = _greedy_assignment(S)
    out = {'assignment': assignment, 'inverse': inverse, 'similarity': S,
           'matched': matched, 'runner_up_gap': gap, 'greedy': greedy,
           'greedy_agrees': bool(np.array_equal(greedy, assignment)),
           'mean_matched': float(np.nanmean(matched))}
    if blocks is not None:
        by_block = np.full((S.shape[1], len(blocks)), np.nan)
        for b, sl in enumerate(blocks):
            Sb = cosine_similarity_matrix(np.asarray(H_query)[:, sl],
                                          np.asarray(H_reference)[:, sl])
            for r in range(S.shape[1]):
                q = inverse[r]
                if q >= 0:
                    by_block[r, b] = Sb[q, r]
        out['by_block'] = by_block
    return out


def apply_assignment(W, H, inverse):
    """Reorder a decomposition's factors into the reference's component order."""
    order = np.asarray(inverse, dtype=int)
    if np.any(order < 0):
        raise ValueError("incomplete assignment; cannot reorder")
    return np.asarray(W)[:, order], np.asarray(H)[order]


def similarity_null_pvalue(observed, null, *, alternative='less'):
    """Empirical p-value of a match similarity against a null distribution.

    ``alternative='less'`` asks "is this subject *less* group-like than an
    equally sized random draw?", which is the transferability question. Uses the
    ``(r + 1) / (B + 1)`` form, so it never returns exactly 0.

    Note the resolution constraint this imposes: with ``B`` draws the smallest
    attainable p-value is ``1 / (B + 1)``, so a study correcting across ``m``
    subjects at level ``q`` needs ``B`` large enough that ``1 / (B + 1)`` clears
    ``q / m``. At ``B = 50`` and 21 subjects nothing can survive
    Benjamini-Hochberg at ``q = 0.05``, whatever the data say.
    """
    null = np.asarray(null, dtype=float)
    null = null[np.isfinite(null)]
    if null.size == 0:
        return {'p': np.nan, 'n_null': 0, 'null_median': np.nan}
    if alternative == 'less':
        r = int(np.sum(null <= observed))
    elif alternative == 'greater':
        r = int(np.sum(null >= observed))
    else:
        raise ValueError(f"alternative must be 'less' or 'greater', got {alternative!r}")
    return {'p': (r + 1) / (null.size + 1), 'n_null': int(null.size),
            'null_median': float(np.median(null)),
            'null_p05': float(np.percentile(null, 5))}
