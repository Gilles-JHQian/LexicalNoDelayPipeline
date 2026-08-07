"""Per-timepoint partial correlation of a behavioural scalar (dataset-agnostic).

Existing readouts in this package reduce a trial's time course to *scalars* first
-- ``stats.timing.timing_readout`` gives duration, peak amplitude, peak latency
-- and only then relate them to behaviour. That throws away *when* a relationship
holds. ``rerp.fit`` does regress over a time axis, but it fits one coefficient
per predictor and lag jointly over the continuous recording; it has no notion of
a per-trial neural value regressed on a per-trial behavioural one.

This module fills that gap: given ``Y`` of shape ``(n_trials, n_times)`` and a
per-trial response ``y``, it returns the partial correlation between them at
*every* time point, controlling for per-trial covariates, plus a permutation null
built the way a cluster test over time requires.

Three design points that decide whether the result means anything:

* **The statistic carried out of here is signed (Fisher-z of a partial
  correlation), not R-squared.** R-squared is non-negative, so a group-level
  sign-flip test has no valid null for it. ``r2_partial`` is returned as a
  descriptive companion; ``sign(r) * r2_partial`` is the thing to plot, because
  an unsigned version hides sign reversals, which are exactly what a spurious
  monotone confound looks like.
* **The permutation permutes once and recomputes the whole time course.**
  ``Y`` is never touched, so every null curve inherits the observed curve's
  temporal autocorrelation exactly -- which is what makes it a legal input to a
  cluster-mass test. Permuting independently per time point would produce white
  null curves, collapse the max-cluster-mass null, and make everything
  significant.
* **Frisch-Waugh-Lovell is an OLS identity, not an approximation, and it is what
  makes this cheap.** The residual-maker depends on neither the time point nor
  the permutation, so it is built once per call and the entire
  ``n_times x n_perm`` grid of correlations becomes two matrix products. Any
  regularization, a missing intercept, or residualizing only one side breaks the
  identity -- see :func:`partial_corr_over_time`.
"""
import logging

import numpy as np

logger = logging.getLogger(__name__)

# Below this many usable trials a correlation is noise, not a measurement. The
# value matches the per-subject floor used elsewhere in this analysis family
# (stats.permutation callers and the nmf_timing gates both use 20).
MIN_TRIALS = 20


def residual_maker(C=None, n=None, *, add_intercept=True):
    """Projection onto the orthogonal complement of ``[1, C]``.

    Returns ``M`` such that ``M @ v`` is ``v`` with everything the covariates can
    explain removed. Built by QR rather than ``inv(C.T @ C)`` so a near-constant
    covariate degrades instead of exploding.

    Parameters
    ----------
    C : array_like, shape (n, k), optional
        Covariates, one column each. None (with *n* given) means intercept only.
    n : int, optional
        Number of rows, required only when ``C`` is None.
    add_intercept : bool
        Prepend a column of ones. Leaving it out is almost always a mistake: the
        Frisch-Waugh-Lovell identity requires the *same* covariate block on both
        sides, and the intercept is part of that block.

    Returns
    -------
    ndarray, shape (n, n)
    """
    if C is None:
        if n is None:
            raise ValueError('give either C or n')
        X = np.ones((int(n), 1)) if add_intercept else np.zeros((int(n), 0))
    else:
        C = np.asarray(C, dtype=float)
        if C.ndim == 1:
            C = C[:, None]
        X = np.column_stack([np.ones(len(C)), C]) if add_intercept else C
    if X.shape[1] == 0:
        return np.eye(X.shape[0])
    Q, _ = np.linalg.qr(X)
    return np.eye(X.shape[0]) - Q @ Q.T


def _fisher_z(r):
    """arctanh with the +/-1 endpoints pulled in so the transform stays finite."""
    return np.arctanh(np.clip(r, -0.999999, 0.999999))


def _partial_from_moments(sw, sy, sx, sz, syy, sxx, szz, sxy, syz, sxz):
    """Partial correlation r(y, x | z) from masked first and second moments.

    Every argument is a sum over the trials that are valid at that time point,
    so this handles a mask that varies over time without ever materializing a
    per-time-point design matrix. All inputs broadcast together.
    """
    with np.errstate(invalid='ignore', divide='ignore'):
        def _corr(sa, sb, saa, sbb, sab):
            cov = sab - sa * sb / sw
            va = saa - sa * sa / sw
            vb = sbb - sb * sb / sw
            return cov / np.sqrt(va * vb)

        r_yx = _corr(sy, sx, syy, sxx, sxy)
        r_yz = _corr(sy, sz, syy, szz, syz)
        r_xz = _corr(sx, sz, sxx, szz, sxz)
        num = r_yx - r_yz * r_xz
        den = np.sqrt((1.0 - r_yz ** 2) * (1.0 - r_xz ** 2))
        return num / den


def partial_corr_over_time(Y, y, C=None, *, mask=None, min_n=MIN_TRIALS):
    """Partial correlation between *y* and each column of *Y*, per time point.

    With ``mask=None`` this takes the Frisch-Waugh-Lovell route: residualize *y*
    and every column of *Y* on the same covariate block once, then the partial
    correlation is the normalized dot product of the two residual vectors. That
    is algebraically identical to the coefficient's partial correlation from the
    full multiple regression -- **provided** there is no regularization, the
    intercept is in the covariate block, *both* sides are residualized
    (residualizing only *Y* gives the semi-partial correlation, a different
    quantity), and both sides use the same rows.

    With a ``mask`` the valid trial set differs per time point, so the identity
    above no longer applies to a single projection. The masked route computes the
    partial correlation in closed form from masked second moments instead; it is
    a few times slower and gives the same answer when the mask is all-True.

    Parameters
    ----------
    Y : array_like, shape (n_trials, n_times)
        Per-trial predictor at each time point. NaN marks an unusable trial.
    y : array_like, shape (n_trials,)
        Per-trial response. NaN marks an unusable trial.
    C : array_like, shape (n_trials, k), optional
        Covariates. An intercept is always added.
    mask : array_like of bool, shape (n_trials, n_times), optional
        Extra per-time-point validity on top of the NaN pattern.
    min_n : int
        Time points with fewer usable trials return NaN rather than a number
        computed from too little data.

    Returns
    -------
    dict
        ``r``, ``z`` (Fisher-z), ``r2_partial``, ``beta``, ``n_eff``, each of
        shape ``(n_times,)``. ``beta`` is the slope on the residualized scale,
        i.e. the coefficient of the full multiple regression.
    """
    Y = np.asarray(Y, dtype=float)
    y = np.asarray(y, dtype=float)
    n, T = Y.shape
    if y.shape != (n,):
        raise ValueError(f'y has shape {y.shape}, expected ({n},)')

    finite = np.isfinite(Y) & np.isfinite(y)[:, None]
    if C is not None:
        Cf = np.asarray(C, dtype=float)
        Cf = Cf[:, None] if Cf.ndim == 1 else Cf
        finite &= np.isfinite(Cf).all(axis=1)[:, None]
    valid = finite if mask is None else (finite & np.asarray(mask, dtype=bool))
    n_eff = valid.sum(axis=0)

    time_varying = not np.all(valid == valid[:, :1])
    if mask is None and not time_varying:
        out = _fwl_route(Y, y, C, valid[:, 0], min_n=min_n)
    else:
        out = _moment_route(Y, y, C, valid, min_n=min_n)
    out['n_eff'] = n_eff
    return out


def _fwl_route(Y, y, C, keep, *, min_n):
    """FWL fast path: one projection, then normalized dot products."""
    n_keep = int(keep.sum())
    T = Y.shape[1]
    nan = np.full(T, np.nan)
    if n_keep < min_n:
        return {'r': nan, 'z': nan.copy(), 'r2_partial': nan.copy(),
                'beta': nan.copy()}
    Ck = None if C is None else np.asarray(C, dtype=float)[keep]
    M = residual_maker(Ck, n=n_keep)
    Yr = M @ Y[keep]
    yr = M @ np.asarray(y, dtype=float)[keep]
    ny = np.linalg.norm(yr)
    nY = np.linalg.norm(Yr, axis=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        r = (Yr.T @ yr) / (nY * ny)
        beta = (Yr.T @ yr) / (nY ** 2)
    r = np.where(nY > 0, r, np.nan)
    return {'r': r, 'z': _fisher_z(r), 'r2_partial': r ** 2,
            'beta': np.where(nY > 0, beta, np.nan)}


def _moment_route(Y, y, C, valid, *, min_n):
    """Masked path: closed-form partial correlation from masked moments.

    Only one covariate column is supported here beyond the intercept, which is
    what the closed form covers; more would need the recursive partial-correlation
    formula and is refused rather than silently approximated.
    """
    Y = np.asarray(Y, dtype=float)
    y = np.asarray(y, dtype=float)
    if C is None:
        z = np.zeros(len(y))
    else:
        Cf = np.asarray(C, dtype=float)
        Cf = Cf[:, None] if Cf.ndim == 1 else Cf
        if Cf.shape[1] != 1:
            raise NotImplementedError(
                'the masked route covers one covariate plus the intercept; '
                f'got {Cf.shape[1]}. Use mask=None for a larger block.')
        z = Cf[:, 0]

    w = valid.astype(float)                       # (n, T)
    Y0 = np.where(valid, Y, 0.0)
    yv = np.where(np.isfinite(y), y, 0.0)[:, None]
    zv = np.where(np.isfinite(z), z, 0.0)[:, None]

    sw = w.sum(axis=0)
    sx = Y0.sum(axis=0)
    sxx = (Y0 ** 2).sum(axis=0)
    sy = (w * yv).sum(axis=0)
    syy = (w * yv ** 2).sum(axis=0)
    sz = (w * zv).sum(axis=0)
    szz = (w * zv ** 2).sum(axis=0)
    sxy = (Y0 * yv).sum(axis=0)
    sxz = (Y0 * zv).sum(axis=0)
    syz = (w * yv * zv).sum(axis=0)

    if C is None:
        with np.errstate(invalid='ignore', divide='ignore'):
            cov = sxy - sx * sy / sw
            vx = sxx - sx * sx / sw
            vy = syy - sy * sy / sw
            r = cov / np.sqrt(vx * vy)
            beta = cov / vx
    else:
        r = _partial_from_moments(sw, sy, sx, sz, syy, sxx, szz, sxy, syz, sxz)
        # beta on the residualized scale, recovered from r and the residual SDs.
        with np.errstate(invalid='ignore', divide='ignore'):
            vx = sxx - sx * sx / sw
            vy = syy - sy * sy / sw
            vz = szz - sz * sz / sw
            r_xz = (sxz - sx * sz / sw) / np.sqrt(vx * vz)
            r_yz = (syz - sy * sz / sw) / np.sqrt(vy * vz)
            sd_x = np.sqrt(vx * (1.0 - r_xz ** 2))
            sd_y = np.sqrt(vy * (1.0 - r_yz ** 2))
            beta = r * sd_y / sd_x
    bad = sw < min_n
    r = np.where(bad, np.nan, r)
    beta = np.where(bad, np.nan, beta)
    return {'r': r, 'z': _fisher_z(r), 'r2_partial': r ** 2, 'beta': beta}


def partial_corr_over_time_perm(Y, y, C=None, *, perm_index, mask=None,
                                min_n=MIN_TRIALS):
    """Fisher-z time courses for a stack of permuted responses.

    Each row of *perm_index* is one permutation applied to *y*, and the **whole**
    time course is recomputed from it. That is the property a cluster-mass test
    needs: ``Y`` is untouched, so every null curve carries exactly the observed
    curve's temporal autocorrelation.

    The cost is two matrix products, not ``n_perm x n_times`` regressions. The
    residual-maker depends on neither the permutation nor the time point, so
    residualizing all ``B`` permuted responses is one ``(n, n) @ (n, B)`` product
    and the entire correlation grid is one ``(T, n) @ (n, B)`` product.

    **The normalization must be recomputed per permutation.** ``||M @ Pi @ y||``
    changes with the permutation; factoring it out of the loop turns the
    statistic into an unnormalized covariance whose null then absorbs
    permutation-to-permutation swings in residual variance.

    Parameters
    ----------
    Y, y, C, mask, min_n
        As in :func:`partial_corr_over_time`.
    perm_index : array_like of int, shape (n_perm, n_trials)
        Row *b* is used as ``y[perm_index[b]]``. Build it with
        ``stats.permutation.within_group_permutation_indices`` so the shuffle
        respects subject (or session) blocks -- a global shuffle destroys the
        between-block structure of the response and inflates the null.

    Returns
    -------
    ndarray, shape (n_perm, n_times)
        Fisher-z per permutation and time point.
    """
    Y = np.asarray(Y, dtype=float)
    y = np.asarray(y, dtype=float)
    perm_index = np.asarray(perm_index, dtype=np.int64)
    n, T = Y.shape
    B = perm_index.shape[0]

    finite = np.isfinite(Y) & np.isfinite(y)[:, None]
    if C is not None:
        Cf = np.asarray(C, dtype=float)
        Cf = Cf[:, None] if Cf.ndim == 1 else Cf
        finite &= np.isfinite(Cf).all(axis=1)[:, None]
    valid = finite if mask is None else (finite & np.asarray(mask, dtype=bool))

    time_varying = not np.all(valid == valid[:, :1])
    if mask is None and not time_varying:
        keep = valid[:, 0]
        n_keep = int(keep.sum())
        if n_keep < min_n:
            return np.full((B, T), np.nan)
        Ck = None if C is None else np.asarray(C, dtype=float)[keep]
        M = residual_maker(Ck, n=n_keep)
        Yr = M @ Y[keep]                                   # (n_keep, T)
        nY = np.linalg.norm(Yr, axis=0)
        # y[perm] then residualize: one (n, n) @ (n, B) product for all B draws.
        yp = y[perm_index.T]                               # (n, B)
        yp = yp[keep]
        yr = M @ yp                                        # (n_keep, B)
        ny = np.linalg.norm(yr, axis=0)                    # per-column, not fixed
        with np.errstate(invalid='ignore', divide='ignore'):
            r = (Yr.T @ yr) / np.outer(nY, ny)             # (T, B)
        return _fisher_z(r).T

    # Masked: the valid set moves with t, so go through the moments. Chunk over
    # permutations to keep the (T, B) intermediates bounded.
    out = np.empty((B, T))
    chunk = max(1, min(B, int(2e7 // max(T, 1))))
    for lo in range(0, B, chunk):
        hi = min(B, lo + chunk)
        for b in range(lo, hi):
            res = partial_corr_over_time(Y, y[perm_index[b]], C, mask=mask,
                                         min_n=min_n)
            out[b] = res['z']
    return out


def group_t_curve(z_stack, *, min_subjects=3):
    """One-sample t across the leading axis, NaN-aware.

    Parameters
    ----------
    z_stack : array_like, shape (n_subjects, n_times)
    min_subjects : int
        Time points with fewer contributing subjects return NaN.

    Returns
    -------
    t : ndarray, shape (n_times,)
    n : ndarray of int, shape (n_times,)
    """
    z = np.asarray(z_stack, dtype=float)
    n = np.isfinite(z).sum(axis=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        m = np.nanmean(z, axis=0)
        s = np.nanstd(z, axis=0, ddof=1)
        t = m / (s / np.sqrt(n))
    return np.where(n >= min_subjects, t, np.nan), n


def accumulate_group_t(shape, *, min_subjects=3):
    """Streaming accumulator for a group t curve over a permutation stack.

    Materializing ``(n_subjects, n_perm, n_times)`` is the obvious way and costs
    about a gigabyte at realistic sizes. The group t needs only the sum and the
    sum of squares across subjects, and both accumulate, so subjects can be
    processed one at a time and discarded.

    Returns an object with ``add(z)`` taking one subject's ``(n_perm, n_times)``
    and ``result()`` returning the ``(n_perm, n_times)`` group t curve.
    """
    return _GroupTAccumulator(shape, min_subjects=min_subjects)


class _GroupTAccumulator:
    def __init__(self, shape, *, min_subjects=3):
        self.s1 = np.zeros(shape)
        self.s2 = np.zeros(shape)
        self.n = np.zeros(shape[-1], dtype=int)
        self.min_subjects = min_subjects

    def add(self, z):
        z = np.asarray(z, dtype=float)
        ok = np.isfinite(z)
        # The validity of a subject-timepoint must not depend on the permutation:
        # the mask is a property of the neural data, which permutation does not
        # touch. A subject that is usable for some draws and not others would
        # silently change the group n across the null.
        per_time = ok.all(axis=0) | ~ok.any(axis=0)
        if not per_time.all():
            raise ValueError(
                'a subject is finite for some permutations and not others at the '
                'same time point; the validity mask must not depend on the '
                'permutation.')
        contributes = ok[0]
        self.s1[:, contributes] += z[:, contributes]
        self.s2[:, contributes] += z[:, contributes] ** 2
        self.n[contributes] += 1

    def result(self):
        n = self.n.astype(float)
        with np.errstate(invalid='ignore', divide='ignore'):
            mean = self.s1 / n
            var = (self.s2 - self.s1 ** 2 / n) / (n - 1.0)
            t = mean / np.sqrt(var / n)
        return np.where(self.n >= self.min_subjects, t, np.nan)
