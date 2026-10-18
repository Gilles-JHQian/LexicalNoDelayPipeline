"""Dataset-independent adjustment of one explicitly assembled hypothesis family."""
from dataclasses import dataclass

import numpy as np
from scipy.stats import false_discovery_control


@dataclass(frozen=True)
class BHResult:
    """BH-adjusted p-values (not posterior probabilities) in input order."""

    p_adjusted: np.ndarray
    reject: np.ndarray
    family_size: int
    alpha: float
    raw_p_cutoff: float | None


def benjamini_hochberg(pvalues, *, alpha: float) -> BHResult:
    """Adjust a complete, one-dimensional family with SciPy's BH procedure.

    The caller owns family membership, deduplication and label-blind exclusion.
    Supply ALL eligible tests, including nonsignificant ones; do not split a
    two-sided test by observed sign. Invalid p-values fail closed, never silently
    change the denominator. Empty families produce empty arrays and no cutoff.
    No input is modified. Rejection uses adjusted p <= alpha. BH control assumes
    valid marginal p-values and independence or appropriate positive dependence.
    """
    values = np.asarray(pvalues)
    if values.ndim != 1 or values.dtype.kind not in 'iuf':
        raise ValueError('pvalues must be a one-dimensional real numeric array')
    p = values.astype(np.float64, copy=True)
    if not np.all(np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError('pvalues must all be finite and in [0, 1]')
    level = np.asarray(alpha)
    if level.ndim != 0 or level.dtype.kind not in 'iuf':
        raise ValueError('alpha must be a real scalar in (0, 1)')
    level = float(level)
    if not np.isfinite(level) or not 0 < level < 1:
        raise ValueError('alpha must be a real scalar in (0, 1)')
    adjusted = false_discovery_control(p, method='bh') if p.size else p.copy()
    reject = adjusted <= level
    cutoff = float(np.max(p[reject])) if reject.any() else None
    return BHResult(adjusted, reject, p.size, level, cutoff)
