"""Trial-distribution effect sizes, without selection, inference, or I/O."""
from __future__ import annotations

import numpy as np


def sample_moments(trials, axis=0):
    """Return finite-sample mean, unbiased variance and count, ignoring NaNs.

    Infinite values are rejected. Fewer than two observations yield an
    undefined (NaN) sample variance; missing observations are never zeros.
    """
    values = np.asarray(trials, dtype=np.float64)
    if np.isinf(values).any():
        raise ValueError("Infinite trial values are not supported")
    present = np.isfinite(values)
    count = present.sum(axis=axis)
    mean = np.full(count.shape, np.nan, dtype=np.float64)
    np.divide(np.nansum(values, axis=axis), count, out=mean, where=count > 0)
    centered = values - np.expand_dims(mean, axis)
    variance = np.full(count.shape, np.nan, dtype=np.float64)
    np.divide(np.nansum(centered * centered, axis=axis), count - 1,
              out=variance, where=count > 1)
    return mean, variance, count


def dprime_from_moments(mean_first, variance_first, mean_second, variance_second):
    """Signed first-minus-second d′ using the unweighted mean class variance.

    Variances must be unbiased trial sample variances (ddof=1). Unequal class
    counts do not change the equal-class variance weighting. Undefined or
    nonpositive pooled variance produces NaN, without a floor or clipping.
    No Hedges correction, row normalization, or hypothesis test is applied.
    """
    m1, v1, m2, v2 = np.broadcast_arrays(*[
        np.asarray(x, dtype=np.float64)
        for x in (mean_first, variance_first, mean_second, variance_second)
    ])
    pooled = (v1 + v2) / 2.0
    valid = (np.isfinite(m1) & np.isfinite(m2) & np.isfinite(v1)
             & np.isfinite(v2) & (v1 >= 0) & (v2 >= 0) & (pooled > 0))
    result = np.full(pooled.shape, np.nan, dtype=np.float64)
    np.divide(m1 - m2, np.sqrt(np.maximum(pooled, 0)),
              out=result, where=valid)
    return result


def dprime(first, second, axis=0):
    """Compute per-sample signed first-minus-second d′ across trial ``axis``.

    Returns ``(effect, moments)``. Moments include each class mean, sample
    variance and finite count, allowing drivers to preserve full provenance.
    The classes may have different trial counts but matching remaining axes.
    """
    first, second = np.asarray(first), np.asarray(second)
    if first.ndim != second.ndim:
        raise ValueError("Trial arrays must have the same number of axes")
    m1, v1, n1 = sample_moments(first, axis)
    m2, v2, n2 = sample_moments(second, axis)
    if m1.shape != m2.shape:
        raise ValueError("Non-trial axes must match exactly")
    return dprime_from_moments(m1, v1, m2, v2), {
        "mean_first": m1, "variance_first": v1, "count_first": n1,
        "mean_second": m2, "variance_second": v2, "count_second": n2,
    }
