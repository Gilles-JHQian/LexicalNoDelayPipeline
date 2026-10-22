"""Project single trials onto a FIXED non-negative basis (dataset-agnostic).

A group decomposition gives spatial weights ``W (n_channels, k)``. Reading out
what each component did on an individual trial means projecting that trial's
channel x time data onto ``W`` with ``W`` held fixed -- a different problem from
fitting, and one the fitting code in :mod:`~lexical_pipeline.decomposition.nmf`
does not cover.

Three projections are provided because they are not equivalent and the choice is
a scientific one:

* ``'soft'``   -- weighted mean of the channels, weights ``W[:, c]``. Stays in
  the data's own units, but carries whatever variance the components share:
  if ``cos(W[:, a], W[:, b])`` is large, component *a*'s trace contains a lot
  of *b*.
* ``'hard'``   -- equal-weight mean over the channels that component *c* wins.
  Same leakage question, decided by a hard assignment instead of a soft one.
* ``'nnls'``   -- the strict projection ``argmin_{h>=0} ||x(t) - W h||^2`` at
  each time point. The only one of the three that removes the shared variance,
  and the only one whose estimand is defined by the model that produced ``W``.

None of them is "the" right answer; run all three and report the disagreement.

Everything here is plain numpy in / numpy out and does no I/O. NaN is treated as
*missing*, never as zero: the weights are renormalized over the channels that
actually have data on that trial.
"""
import itertools
import logging
import warnings

import numpy as np

logger = logging.getLogger(__name__)

# Above this many components the 2^k subset enumeration stops being the cheaper
# route and scipy's Lawson-Hanson loop takes over.
NNLS_ENUMERATE_MAX_K = 6


def row_l2_scale(V_raw, *, neg_handling='truncate', shift_value=0.0):
    """Recover the per-row norms that ``l2_normalize_rows`` divided out.

    A decomposition fitted on ``X = l2_normalize_rows(rectify(V_raw))`` has
    thrown away each row's amplitude: ``W``'s rows encode only *which* component
    a row belongs to, in what proportion, not *how strong* that row was. When the
    original ``V_raw`` is available (drivers commonly store it beside ``X``), the
    discarded scale is exactly recoverable, which makes an amplitude-restored
    basis ``diag(s) @ W`` possible as a robustness arm.

    Parameters
    ----------
    V_raw : np.ndarray, shape (n_rows, n_features)
        The pre-rectification, pre-normalization matrix.
    neg_handling : {'truncate', 'shift'}
        Which rectification was applied before the row-L2 step. Must match the
        fit, or the returned scale is not the one that was divided out.
    shift_value : float
        The shift that ``shift_to_nonneg`` applied, when *neg_handling* is
        ``'shift'``.

    Returns
    -------
    np.ndarray, shape (n_rows,)
        Row L2 norms after rectification. Rows that rectified to all-zero get
        norm 0; the caller decides what to do with them (they were dropped by
        ``l2_normalize_rows(drop_zero=True)`` at fit time).
    """
    arr = np.asarray(V_raw, dtype=float)
    if neg_handling == 'truncate':
        rect = np.clip(arr, 0.0, None)
    elif neg_handling == 'shift':
        rect = np.clip(arr - shift_value, 0.0, None)
    else:
        raise ValueError(
            f"neg_handling must be 'truncate' or 'shift', got {neg_handling!r}"
        )
    return np.linalg.norm(rect, axis=1)


def component_purity(W):
    """Per component, the share of its total weight held by the channels it wins.

    ``purity[c] = sum_{e : argmax_k W[e,k] == c} W[e,c] / sum_e W[e,c]``.

    This is the diagnostic that decides whether a ``'soft'`` projection of
    component *c* is a measurement of *c* at all. A subject whose channel set
    contains no ``c``-dominant channel still yields a perfectly smooth, plausible
    ``'soft'`` trace -- built entirely out of the other components' channels.
    Purity near 0 is that situation, and it is invisible in the trace itself.

    Parameters
    ----------
    W : np.ndarray, shape (n_channels, k)
        Non-negative weights, restricted to the channel set being projected.

    Returns
    -------
    np.ndarray, shape (k,)
        Purity per component; 0 where the column sums to 0.
    """
    arr = np.asarray(W, dtype=float)
    labels = np.argmax(arr, axis=1)
    total = arr.sum(axis=0)
    won = np.array([arr[labels == c, c].sum() for c in range(arr.shape[1])])
    return np.divide(won, total, out=np.zeros_like(total),
                     where=total > np.finfo(float).eps)


def component_identifiability(W):
    """How well each component can be separated from the others on this basis.

    For the least-squares (and hence NNLS) estimate of component *c*'s amplitude,
    ``Var(h_c) = sigma^2 / ||P_perp w_c||^2``, where ``P_perp`` projects out the
    other columns. So ``||P_perp w_c||^2`` is the inverse-variance of that
    estimate: a component whose weight vector nearly lies in the span of the
    others cannot be read out, however many channels there are.

    Parameters
    ----------
    W : np.ndarray, shape (n_channels, k)

    Returns
    -------
    dict
        ``residual_norm2`` : (k,) ``||P_perp w_c||^2`` per component.
        ``cond`` : float, condition number of ``W``.
        ``cosine`` : (k, k) pairwise cosine similarity of the columns.
    """
    arr = np.asarray(W, dtype=float)
    n_ch, k = arr.shape
    resid = np.zeros(k)
    for c in range(k):
        others = np.delete(arr, c, axis=1)
        if others.size == 0 or n_ch == 0:
            resid[c] = float(arr[:, c] @ arr[:, c])
            continue
        coef, *_ = np.linalg.lstsq(others, arr[:, c], rcond=None)
        r = arr[:, c] - others @ coef
        resid[c] = float(r @ r)
    norms = np.linalg.norm(arr, axis=0)
    safe = np.where(norms > np.finfo(float).eps, norms, 1.0)
    unit = arr / safe
    cosine = unit.T @ unit
    cond = float(np.linalg.cond(arr)) if n_ch >= k else np.inf
    return {'residual_norm2': resid, 'cond': cond, 'cosine': cosine}


def _nnls_enumerate(W, X, tol=1e-9):
    """Exact non-negative least squares by vectorized active-set enumeration.

    Solves ``argmin_{h>=0} ||x - W h||^2`` for every row of *X* at once. For
    small ``k`` the optimal active set can simply be enumerated: the problem is a
    strictly convex QP (``W.T @ W`` positive definite), so the minimizer is
    unique and is the one support satisfying both primal feasibility
    (``h_S >= 0``) and the KKT dual condition (``w_j . (x - W_S h_S) <= 0`` for
    every ``j`` outside the support). Every candidate support is solved in a
    single batched ``solve``, so the cost is ``2^k`` small linear solves for the
    whole batch instead of an iterative loop per row.

    The empty support is a genuine candidate, not an edge case: it is the
    solution whenever ``W.T x <= 0``, i.e. whenever the data are anticorrelated
    with every component. It is handled by initializing the incumbent residual to
    ``||x||^2`` with ``h = 0``.

    Parameters
    ----------
    W : np.ndarray, shape (n_channels, k)
    X : np.ndarray, shape (n_rows, n_channels)
        Observations, one per row. Must be finite.
    tol : float
        Slack for the feasibility comparisons.

    Returns
    -------
    np.ndarray, shape (n_rows, k)
        The non-negative solutions.
    """
    W = np.asarray(W, dtype=float)
    X = np.asarray(X, dtype=float)
    n_rows, k = X.shape[0], W.shape[1]
    G = W.T @ W
    b = X @ W
    # Incumbent = the empty support: h = 0, residual ||x||^2.
    best = np.einsum('ni,ni->n', X, X)
    H = np.zeros((n_rows, k))
    idx = np.arange(k)
    for size in range(1, k + 1):
        for S in itertools.combinations(range(k), size):
            S = list(S)
            GS = G[np.ix_(S, S)]
            try:
                hS = np.linalg.solve(GS, b[:, S].T).T
            except np.linalg.LinAlgError:
                # A singular sub-Gram means this support is not a candidate.
                continue
            ok = np.all(hS >= -tol, axis=1)
            if not ok.any():
                continue
            for j in np.setdiff1d(idx, S):
                ok &= (b[:, j] - hS @ G[S, j]) <= tol
                if not ok.any():
                    break
            if not ok.any():
                continue
            res = (best * 0.0) + np.einsum('ni,ni->n', X, X)
            res = res - 2.0 * np.einsum('ni,ni->n', b[:, S], hS)
            res = res + np.einsum('ni,ij,nj->n', hS, GS, hS)
            # Strict '<' with a fixed subset order keeps ties deterministic.
            upd = ok & (res < best)
            if not upd.any():
                continue
            rows = np.flatnonzero(upd)
            best[rows] = res[rows]
            H[rows, :] = 0.0
            H[np.ix_(rows, S)] = hS[rows]
    return H


def _nnls_scipy(W, X):
    """Row-by-row reference NNLS via ``scipy.optimize.nnls``."""
    from scipy.optimize import nnls

    W = np.asarray(W, dtype=float)
    X = np.asarray(X, dtype=float)
    out = np.empty((X.shape[0], W.shape[1]))
    for i in range(X.shape[0]):
        out[i], _ = nnls(W, X[i])
    return out


def project_trials(X, W, *, method='soft', labels=None, dominance=None,
                   dominance_min=None, row_scale=None, min_channels=1,
                   nnls_backend='auto', nnls_tol=1e-9):
    """Project single trials onto a fixed non-negative basis.

    Parameters
    ----------
    X : np.ndarray, shape (n_trials, n_channels, n_times)
        Single-trial data. May contain NaN. NaN is treated as missing: the
        weights are renormalized over the channels that are present on that
        trial. A channel that is NaN at some time points but not others is
        rejected (see Notes).
    W : np.ndarray, shape (n_channels, k)
        Non-negative weights, rows aligned with ``X``'s channel axis.
    method : {'soft', 'hard', 'nnls', 'least_squares'}
        ``'soft'``  ``y[n,c,t] = sum_e W[e,c] x[n,e,t] / sum_e W[e,c]``
        ``'hard'``  equal-weight mean over the channels component *c* wins
        ``'nnls'``  ``h[n,:,t] = argmin_{h>=0} ||x[n,:,t] - W h||^2``
        ``'least_squares'``  unconstrained signed coefficients for semi-NMF;
        minimum-norm solution when the usable basis is rank deficient.
    labels : np.ndarray, shape (n_channels,), optional
        Hard component assignment for ``method='hard'``. Defaults to
        ``argmax(W, axis=1)``.
    dominance : np.ndarray, shape (n_channels,), optional
        Per-channel concentration of the winning component. Only used when
        *dominance_min* is given.
    dominance_min : float, optional
        Additionally require ``dominance > dominance_min`` for a channel to
        count under ``method='hard'``.
    row_scale : np.ndarray, shape (n_channels,), optional
        Divide each channel's data by this before projecting, to put the trials
        in the units the basis was fitted in (see :func:`row_l2_scale`). Zeros
        and non-finite entries disable the channel.
    min_channels : int
        A trial-component cell with fewer than this many usable channels is
        returned as NaN. Both least-squares methods additionally require at least ``k``.
    nnls_backend : {'auto', 'enumerate', 'scipy'}
        ``'auto'`` enumerates for ``k <= 6`` and falls back to scipy above that.
        ``'scipy'`` forces the reference solver, for cross-checking.
    nnls_tol : float
        Feasibility slack for the enumeration.

    Returns
    -------
    Y : np.ndarray, shape (n_trials, k, n_times), float32
    info : dict
        ``method``, ``n_channels_used`` (n_trials, k), ``n_trials_dropped``,
        ``purity`` (k,), ``time_varying_nan_trials`` (indices), and for
        ``'nnls'`` also ``zero_fraction`` (k,) -- the share of (trial, time)
        cells clamped to exactly zero, which is the reason an absolute
        baseline-SD threshold cannot be applied to an NNLS trace.

    Notes
    -----
    Whole trial-channel cells being NaN (the usual outcome of trial-level
    outlier removal) means the valid channel set is constant across time within
    a trial, which is what makes one design matrix per trial enough. That is
    checked, not assumed: a channel whose NaN pattern varies over time within a
    trial is dropped for that trial and the trial index is reported in
    ``info['time_varying_nan_trials']``.
    """
    X = np.asarray(X, dtype=float)
    W = np.asarray(W, dtype=float)
    if X.ndim != 3:
        raise ValueError(f"X must be (n_trials, n_channels, n_times), got {X.shape}")
    if W.ndim != 2 or W.shape[0] != X.shape[1]:
        raise ValueError(
            f"W must be (n_channels, k) with n_channels={X.shape[1]}, got {W.shape}"
        )
    if method not in ('soft', 'hard', 'nnls', 'least_squares'):
        raise ValueError(f"method must be 'soft', 'hard', 'nnls' or 'least_squares', got {method!r}")
    n_trials, n_ch, n_times = X.shape
    k = W.shape[1]

    if row_scale is not None:
        scale = np.asarray(row_scale, dtype=float)
        if scale.shape != (n_ch,):
            raise ValueError(f"row_scale must be ({n_ch},), got {scale.shape}")
        usable_scale = np.isfinite(scale) & (scale > np.finfo(float).eps)
        safe = np.where(usable_scale, scale, 1.0)
        X = X / safe[None, :, None]
        X[:, ~usable_scale, :] = np.nan

    finite = np.isfinite(X)
    valid = finite.all(axis=2)          # (n_trials, n_ch) -- present at every t
    any_finite = finite.any(axis=2)
    time_varying = np.flatnonzero((any_finite & ~valid).any(axis=1))
    if time_varying.size:
        warnings.warn(
            f"{time_varying.size} trial(s) have channels whose NaN pattern varies "
            "over time; those channels are dropped for those trials"
        )
    X = np.where(valid[:, :, None], X, 0.0)

    purity = component_purity(W)
    Y = np.full((n_trials, k, n_times), np.nan, dtype=np.float32)
    n_used = np.zeros((n_trials, k), dtype=np.int32)
    info = {'method': method, 'purity': purity,
            'time_varying_nan_trials': time_varying}

    if method in ('soft', 'hard'):
        if method == 'soft':
            Wsel = W
        else:
            lab = np.argmax(W, axis=1) if labels is None else np.asarray(labels)
            keep = np.ones(n_ch, dtype=bool)
            if dominance_min is not None:
                if dominance is None:
                    raise ValueError("dominance_min requires dominance")
                keep = np.asarray(dominance, dtype=float) > dominance_min
            Wsel = np.zeros_like(W)
            for c in range(k):
                Wsel[(lab == c) & keep, c] = 1.0
        # den[n, c] = sum over that trial's valid channels; the NaN pattern is
        # constant in time, so this is (n_trials, k), not (n_trials, k, n_times).
        den = valid.astype(float) @ Wsel                       # (n_trials, k)
        cnt = valid.astype(float) @ (Wsel > 0).astype(float)   # (n_trials, k)
        num = np.einsum('net,ek->nkt', X, Wsel)                # (n_trials, k, n_times)
        with np.errstate(invalid='ignore', divide='ignore'):
            proj = num / den[:, :, None]
        ok = (den > np.finfo(float).eps) & (cnt >= min_channels)
        Y[:] = np.where(ok[:, :, None], proj, np.nan).astype(np.float32)
        n_used = cnt.astype(np.int32)
    else:
        backend = nnls_backend
        if backend == 'auto':
            backend = 'enumerate' if k <= NNLS_ENUMERATE_MAX_K else 'scipy'
        need = max(min_channels, k)
        zero_hits = np.zeros(k)
        zero_cells = 0
        # One design matrix per distinct NaN pattern, not per timepoint.
        patterns = {}
        for n in range(n_trials):
            patterns.setdefault(valid[n].tobytes(), []).append(n)
        for key, rows in patterns.items():
            mask = np.frombuffer(key, dtype=bool)
            m = int(mask.sum())
            if m < need:
                continue
            Wv = W[mask]
            obs = X[np.ix_(rows, np.flatnonzero(mask))]        # (n_r, m, n_times)
            flat = obs.transpose(0, 2, 1).reshape(-1, m)       # (n_r * n_times, m)
            if method == 'least_squares':
                sol = np.linalg.lstsq(Wv, flat.T, rcond=None)[0].T
            elif backend == 'scipy':
                sol = _nnls_scipy(Wv, flat)
            else:
                sol = _nnls_enumerate(Wv, flat, tol=nnls_tol)
            sol = sol.reshape(len(rows), n_times, k).transpose(0, 2, 1)
            Y[rows] = sol.astype(np.float32)
            n_used[rows, :] = m
            zero_hits += (sol == 0.0).sum(axis=(0, 2))
            zero_cells += len(rows) * n_times
        info['zero_fraction'] = (zero_hits / zero_cells if zero_cells else
                                 np.full(k, np.nan))
        info['identifiability'] = component_identifiability(W)

    info['n_channels_used'] = n_used
    info['n_trials_dropped'] = int(np.isnan(Y).all(axis=2).all(axis=1).sum())
    logger.info(
        "project_trials(%s): %d trials x %d components, %d fully dropped",
        method, n_trials, k, info['n_trials_dropped'],
    )
    return Y, info
