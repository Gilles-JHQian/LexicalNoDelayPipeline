"""Overlap-corrected rERP fit (the deconvolution step).

Primary backbone: :func:`mne.stats.linear_regression_raw` -- it builds the
time-expanded predictor matrix over the continuous recording, solves the full
system ``Y = bX`` with overlap correction, and returns one coefficient time
course (``Evoked``) per event_id kernel and per covariate. So the two target
kernels are read out directly as ``evokeds['up_lex']`` (UP-locked Nonword-Word)
and ``evokeds['off_lex']`` (offset-locked), each on its own per-anchor window.

Fallback for subjects the VIF gate flags (or when regularization is wanted):
:func:`fit_rerp_ridge` builds the same design (``design.build_design_matrix``)
and solves it with ridge (sklearn ``RidgeCV``), returning kernels in the same
dict form.

Dataset-agnostic: windows / events / covariates are supplied by the caller.
"""
import logging

import numpy as np
from mne.stats import linear_regression_raw

from lexical_pipeline.rerp import design as _design

logger = logging.getLogger(__name__)


def _windows_to_dicts(windows, keys):
    """Split a ``{name: (tmin, tmax)}`` window map into per-key tmin/tmax dicts."""
    tmin = {k: windows[k][0] for k in keys if k in windows}
    tmax = {k: windows[k][1] for k in keys if k in windows}
    return tmin, tmax


def _drop_zero_covariates(covariates):
    """Drop all-zero covariate columns (e.g. up_logfreq with no frequency map)."""
    keep = [c for c in covariates.columns if np.any(covariates[c].to_numpy() != 0)]
    dropped = [c for c in covariates.columns if c not in keep]
    if dropped:
        logger.info("fit_rerp: dropping all-zero covariates %s", dropped)
    return covariates[keep]


def fit_rerp(raw_hg, events, event_id, covariates, windows,
             solver="cholesky", reject=None, decim=1):
    """OLS overlap-corrected rERP via ``linear_regression_raw``.

    Parameters
    ----------
    raw_hg : mne.io.Raw          continuous, normalized HG envelope.
    events : np.ndarray (n,3)    from :func:`design.assemble_rerp_events`.
    event_id : dict[str, int]    anchor kernels.
    covariates : pandas.DataFrame  per-event-row covariate values.
    windows : dict[str, (float, float)]   per event_id / covariate name.
    solver : str                 passed to linear_regression_raw ('cholesky').
    reject, decim :              passed through (artifact rejection / decimation).

    Returns
    -------
    dict[str, mne.Evoked]
        Coefficient kernels keyed by event_id name and covariate name.
    """
    cov = _drop_zero_covariates(covariates)
    keys = list(event_id.keys()) + list(cov.columns)
    tmin, tmax = _windows_to_dicts(windows, keys)
    logger.info("fit_rerp (OLS): %d events, kernels=%s, covariates=%s",
                len(events), list(event_id), list(cov.columns))
    if solver == "sparse_cholesky":
        return _fit_sparse_cholesky(raw_hg, events, event_id, cov, windows,
                                    reject=reject, decim=decim)
    evokeds = linear_regression_raw(
        raw_hg, events=events, event_id=event_id,
        tmin=tmin, tmax=tmax, covariates=cov,
        solver=solver, reject=reject, decim=decim,
    )
    return evokeds


def fit_rerp_ridge(raw_hg, events, event_id, covariates, windows,
                   alphas=(1e-1, 1e0, 1e1, 1e2, 1e3)):
    """Ridge fallback: build the design explicitly and solve with RidgeCV.

    Same predictor blocks as the OLS path; use for subjects the VIF gate flags.
    Returns kernels as ``dict[name -> (times, coef[n_ch, n_lags])]``.
    """
    from sklearn.linear_model import RidgeCV

    sf = raw_hg.info["sfreq"]
    n_times = raw_hg.n_times
    cov = _drop_zero_covariates(covariates)
    X, col_slices = _design.build_design_matrix(
        events, event_id, cov, windows, sf, n_times)
    Y = raw_hg.get_data().T  # (n_times, n_ch)

    model = RidgeCV(alphas=alphas, fit_intercept=True)
    model.fit(X, Y)
    coef = np.asarray(model.coef_)  # (n_ch, total_cols)
    logger.info("fit_rerp_ridge: alpha=%s, X=%s", getattr(model, "alpha_", None), X.shape)

    out = {}
    for name, sl in col_slices.items():
        t0 = windows[name][0]
        lags = np.arange(sl.stop - sl.start) / sf + t0
        out[name] = (lags, coef[:, sl])
    return out


def _fit_sparse_cholesky(raw_hg, events, event_id, cov, windows, *, reject=None, decim=1):
    """OLS on the established FIR design, preserving simultaneous anchors.

    Opt-in; same no-intercept objective as MNE, same active sample support.
    The caller must validate the design. No rank-deficient/ridge fallback.
    """
    from scipy.linalg import cho_factor, cho_solve
    from mne import EvokedArray
    if reject is not None or decim != 1:
        raise ValueError("sparse_cholesky requires preselected support and decim=1")
    sf = raw_hg.info["sfreq"]
    ev = np.asarray(events).copy()
    ev[:, 0] -= raw_hg.first_samp
    X, slices = _design.build_design_matrix(ev, event_id, cov, windows, sf, raw_hg.n_times)
    active = np.unique(X.nonzero()[0])
    X = X[active]
    Y = raw_hg.get_data()[:, active].T
    if not np.isfinite(Y).all() or not np.isfinite(X.data).all():
        raise ValueError("Non-finite continuous rERP input")
    gram = (X.T @ X).toarray()
    coef = cho_solve(cho_factor(gram), X.T @ Y).T
    out = {}
    for name, sl in slices.items():
        count = int(np.count_nonzero(ev[:, 2] == event_id[name])) if name in event_id else int(np.count_nonzero(cov[name]))
        out[name] = EvokedArray(coef[:, sl], raw_hg.info.copy(),
                               tmin=round(windows[name][0] * sf) / sf,
                               comment=name, nave=count, verbose=False)
    return out
