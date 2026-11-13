"""Event-anchored point-value resampling, independent of datasets and labels.

Coordinates are explicitly not physical seconds. Filters operate in source
seconds; all channels of a trial share its inverse map and anti-alias filter.
"""
from __future__ import annotations
import numpy as np
from scipy.ndimage import convolve1d
from scipy.signal import firwin

METHOD_VERSION = "event-piecewise-linear-v1"


def map_piecewise(values, source_knots, target_knots):
    """Map event coordinates; unavailable/out-of-domain values remain NaN."""
    x, a, b = (np.asarray(v, float) for v in (values, source_knots, target_knots))
    if a.ndim != 1 or b.shape != a.shape or len(a) < 2:
        raise ValueError("Knots must be equal-length vectors")
    if not np.isfinite(a).all() or not np.isfinite(b).all() or np.any(np.diff(a) <= 0) or np.any(np.diff(b) <= 0):
        return np.full(x.shape, np.nan)
    return np.interp(x, a, b, left=np.nan, right=np.nan)


def build_piecewise_time_map(source_knots, target_knots, output_grid, *, min_source_segment=0.):
    """Return a common-grid inverse map with explicit invalid trial reasons.

    No epsilon repair, knot reordering or extrapolation is permitted. Minimum
    source durations apply to all segments, including any explicit flank knots.
    """
    a, b, u = (np.asarray(v, float) for v in (source_knots, target_knots, output_grid))
    if a.ndim != 2 or b.ndim != 1 or a.shape[1] != len(b) or len(b) < 2:
        raise ValueError("Expected trials x knots and common target knots")
    if (u.ndim != 1 or len(u) < 2 or not np.isfinite(u).all() or np.any(np.diff(u) <= 0)
            or not np.isfinite(b).all() or np.any(np.diff(b) <= 0)
            or u[0] < b[0] or u[-1] > b[-1] or min_source_segment < 0):
        raise ValueError("Invalid target coordinate grid or duration threshold")
    delta = np.diff(a, axis=1)
    reasons = np.full(len(a), "", dtype=object)
    for i in range(len(a)):
        if not np.isfinite(a[i]).all(): reasons[i] = "missing_anchor"
        elif np.any(delta[i] <= 0): reasons[i] = "nonpositive_segment"
        elif np.any(delta[i] < min_source_segment - 1e-12): reasons[i] = "insufficient_source_samples"
    valid = reasons == ""
    inverse = np.full((len(a), len(u)), np.nan)
    for i in np.flatnonzero(valid): inverse[i] = np.interp(u, b, a[i])
    forward = np.full_like(delta, np.nan)
    forward[valid] = np.diff(b) / delta[valid]
    inverse_slopes = np.full_like(delta, np.nan)
    inverse_slopes[valid] = delta[valid] / np.diff(b)
    return dict(source_knots=a, target_knots=b, coordinate=u, inverse_source_times=inverse,
                forward_slopes=forward, inverse_slopes=inverse_slopes,
                mapping_valid=valid, invalid_reason=reasons)


def warp_trial_array(data, source_times, mapping):
    """Resample trial x channel x time using a support-aware anti-alias FIR.

    For compression, one source-clock low-pass per trial is selected from its
    largest output-source step. Kaiser beta=5, cutoff=0.9*new Nyquist, length
    2*ceil(10*compression)+1. Full finite FIR support is mandatory: neither
    padding nor NaN bridging contributes an output sample. Expansion uses
    linear interpolation. Constant signals preserve amplitude; no Jacobian.
    """
    x, t = np.asarray(data, float), np.asarray(source_times, float)
    q = np.asarray(mapping["inverse_source_times"], float)
    if x.ndim != 3 or t.ndim != 1 or x.shape[2] != len(t) or x.shape[0] != len(q) or len(t) < 2:
        raise ValueError("Array/time/map dimensions disagree")
    dt = np.diff(t)
    if not np.isfinite(t).all() or np.any(dt <= 0) or not np.allclose(dt, dt[0], atol=1e-10, rtol=1e-9):
        raise ValueError("Source times must be finite and uniformly sampled")
    fs = 1. / dt[0]
    out = np.full((len(x), x.shape[1], q.shape[1]), np.nan)
    ratio, cutoff, halfwidth = np.full(len(x), np.nan), np.full(len(x), np.nan), np.zeros(len(x), int)
    for i in np.flatnonzero(mapping["mapping_valid"]):
        ratio[i] = float(np.max(np.diff(q[i])) * fs)
        y = x[i].copy()
        finite = np.isfinite(y)
        if ratio[i] > 1. + 1e-9:
            halfwidth[i] = int(np.ceil(10 * ratio[i]))
            cutoff[i] = .45 * fs / ratio[i]
            taps = firwin(2*halfwidth[i]+1, cutoff[i], fs=fs, window=("kaiser", 5.))
            y = convolve1d(np.where(finite, y, 0.), taps, axis=-1, mode="constant", cval=0.)
            support = convolve1d(finite.astype(float), np.ones(len(taps)), axis=-1, mode="constant", cval=0.)
            y[support < len(taps)-.5] = np.nan
        z = (q[i]-t[0]) * fs
        near = np.rint(z)
        z = np.where(np.abs(z-near) < 1e-8, near, z)
        lo, hi = np.floor(z).astype(int), np.ceil(z).astype(int)
        inside = (lo >= 0) & (hi < len(t))
        lo, hi = np.clip(lo, 0, len(t)-1), np.clip(hi, 0, len(t)-1)
        frac = z-lo
        ok = inside[None, :] & np.isfinite(y[:,lo]) & np.isfinite(y[:,hi])
        v = y[:,lo]*(1-frac) + y[:,hi]*frac
        out[i] = np.where(ok, v, np.nan)
    return dict(zscore=out, finite_mask=np.isfinite(out),
                complete_channel=np.isfinite(out).all(axis=-1),
                max_source_step_samples=ratio, antialias_cutoff_hz=cutoff,
                antialias_halfwidth_samples=halfwidth)
