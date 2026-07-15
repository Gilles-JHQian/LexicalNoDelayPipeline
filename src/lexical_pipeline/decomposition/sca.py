"""Sparse Component Analysis (SCA) factorization math (dataset-agnostic).

Thin wrapper over glaserlab/sca (github.com/glaserlab/sca; Zimnik et al.,
*Neuron* 2026). Linear SCA factorizes time-major activity ``X`` (n_time,
n_neurons) as::

    X ~= (X U + b_u) V + b_v

with an L1 penalty on the latent ``Z = X U + b_u`` (temporal sparsity), an
orthogonality PENALTY on the loadings ``V`` (orth=False), and each row of ``V``
hard-constrained to unit norm. Signed input is accepted natively -- there is NO
positive/negative split or shift-to-nonnegative step, unlike classical NMF.

This is the SCA analog of :mod:`lexical_pipeline.decomposition.nmf` /
:mod:`~lexical_pipeline.decomposition.semi_nmf`: the same "run_* returns raw
numpy + a diagnostics dict, no I/O" shape.

Dependencies: ``torch`` + ``geotorch`` + the ``sca`` package are NOT declared in
pyproject (installs are ``--no-deps``); they live only in the dedicated
``sca_test`` conda env. They are imported lazily inside :func:`run_sca` -- the
dpca.py precedent -- so the rest of ``lexical_pipeline.decomposition`` never
depends on them and importing this module in the normal env stays cheap.
"""
import logging

import numpy as np

# Re-export for API symmetry with the nmf/semi_nmf drivers. NOTE: this metric
# is ``||X - WH|| / ||X||`` and OMITS the SCA decoder bias b_v -- the driver
# computes a bias-aware reconstruction error itself and should not rely on this.
from .nmf import compute_reconstruction_error  # noqa: F401

logger = logging.getLogger(__name__)


def run_sca(X, k, lam_sparse=None, lam_orthog=None, n_epochs=3000, lr=None,
            orth=False, init='pca', random_state=42, sample_weight=None,
            verbose=True):
    """Fit linear SCA and return the latent, loadings, and diagnostics.

    Parameters
    ----------
    X : np.ndarray, shape (n_time, n_neurons)
        TIME-MAJOR signed data (upstream SCA convention). The iEEG driver
        builds an electrode-major matrix ``V`` of shape ``(n_elec, 4T)`` and
        passes ``V.T`` here. NaNs/Infs must be handled by the caller -- SCA
        silently yields a NaN loss otherwise (see the finite-value guard below).
    k : int
        Number of components (upstream ``n_components``).
    lam_sparse, lam_orthog : float or None
        L1-sparsity / orthogonality penalty weights. ``None`` lets upstream
        derive them from ``lam_sparse_ratio=.1`` / ``lam_orthog_ratio=.1``
        (initial penalty ~= 10% of the reconstruction error). Do NOT lower or
        disable ``lam_orthog`` -- it causes over-sparsification (loadings split
        into ever more collinear dimensions).
    n_epochs : int
        Optimizer epochs (upstream default 3000).
    lr : float or None
        Learning rate (``None`` -> upstream default 1e-3).
    orth : bool
        Keep ``False`` -- orthogonality as a penalty term, not a (slower,
        sometimes messier) manifold constraint.
    init : {'pca', 'varimax', 'rand'}
        Latent/loading initialization; ``'pca'`` for a single population.
    random_state : int
        Upstream ``SCA`` exposes no seed; we set ``torch.manual_seed`` and
        ``np.random.seed`` at entry so the optimizer trajectory is reproducible.
        With ``init='pca'`` the fit is already near-deterministic. Accepted
        mainly for signature symmetry with ``run_nmf`` / ``run_semi_nmf``.
    sample_weight : np.ndarray, shape (n_time, 1), or None
        Per-timepoint weights (see ``sca.util.get_sample_weights``). ``None``
        weights every timepoint equally.
    verbose : bool
        Log a one-line fit summary.

    Returns
    -------
    latent : np.ndarray, shape (n_time, k)
        The sparse latent ``Z = X U + b_u`` (detached from torch to numpy).
    loadings : dict
        ``'U'``  (n_neurons, k)  encoder;
        ``'V'``  (k, n_neurons)  decoder/loadings, each ROW unit-norm;
        ``'b_u'`` (k,)           encoder bias;
        ``'b_v'`` (n_neurons,)   decoder bias.
    info : dict
        ``'r2_score'``, ``'reconstruction_loss'`` (floats);
        ``'explained_squared_activity'`` (k,);
        ``'losses'`` (n_epochs,) per-epoch loss curve;
        ``'converged'`` (bool, last-two-epoch relative-Δloss heuristic);
        effective ``'lam_sparse'``, ``'lam_orthog'``, ``'lr'``, ``'n_epochs'``,
        ``'orth'``, ``'init'``; and ``'model'`` (the fitted SCA instance).
    """
    try:
        import torch
        from sca.models import SCA
    except ImportError as e:  # geotorch is pulled in transitively by `sca`
        raise ImportError(
            "SCA requires torch + geotorch + the glaserlab/sca package, which "
            "are installed ONLY in the dedicated 'sca_test' conda env (they are "
            "intentionally not lexical_pipeline dependencies). Run "
            "`conda activate sca_test` before invoking run_sca. "
            f"Original import error: {e}"
        ) from e

    torch.manual_seed(random_state)
    np.random.seed(random_state)

    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"run_sca: X must be 2-D (n_time, n_neurons), got {X.shape}")
    if not np.all(np.isfinite(X)):
        raise ValueError(
            "run_sca: X contains non-finite values (NaN/Inf). SCA does not "
            "error on these -- it silently returns a NaN loss -- so the caller "
            "must clean X (e.g. np.nan_to_num) before calling."
        )

    sca = SCA(
        n_components=k,
        lam_sparse=lam_sparse,
        lam_orthog=lam_orthog,
        n_epochs=n_epochs,
        lr=lr,
        orth=orth,
        init=init,
    )
    latent_t = sca.fit_transform(X, sample_weight=sample_weight)  # torch tensor
    latent = _to_numpy(latent_t)                                  # (n_time, k)

    loadings = {
        'U': _to_numpy(sca.params['U']),          # (n_neurons, k)
        'V': _to_numpy(sca.params['V']),          # (k, n_neurons), rows unit-norm
        'b_u': _to_numpy(sca.params['b_u']).ravel(),
        'b_v': _to_numpy(sca.params['b_v']).ravel(),
    }

    losses = _to_numpy(sca.losses).ravel().astype(np.float64)
    converged = bool(
        losses.size >= 2 and losses[-2] != 0.0
        and abs(losses[-1] - losses[-2]) / abs(losses[-2]) < 1e-4
    )

    eff_lr = getattr(sca, 'lr', lr)
    info = {
        'r2_score': float(sca.r2_score),
        'reconstruction_loss': float(sca.reconstruction_loss),
        'explained_squared_activity':
            _to_numpy(sca.explained_squared_activity).ravel(),
        'losses': losses,
        'converged': converged,
        'n_epochs': int(n_epochs),
        'lr': float(eff_lr) if eff_lr is not None else 1e-3,
        'lam_sparse': _effective_lam(sca, 'lam_sparse', lam_sparse),
        'lam_orthog': _effective_lam(sca, 'lam_orthog', lam_orthog),
        'orth': bool(orth),
        'init': str(init),
        'model': sca,
    }

    if verbose:
        logger.info(
            f"  SCA k={k}: r2={info['r2_score']:.4f}, "
            f"final loss={losses[-1]:.6g}, converged~{converged}, "
            f"lam_sparse={info['lam_sparse']:.4g}, "
            f"lam_orthog={info['lam_orthog']:.4g}"
        )

    return latent, loadings, info


def _to_numpy(x):
    """Detach a torch tensor (or pass an array-like) to a numpy array."""
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _effective_lam(sca, attr, passed):
    """Best-effort read of the penalty weight actually used by the fit.

    Upstream may store the auto-derived value on the model; fall back to the
    passed-in value (which may be ``None`` when the ratio-based default was
    used). Returns a float (0.0 for an unknown ``None``).
    """
    val = getattr(sca, attr, None)
    if val is None:
        val = passed
    if val is None:
        return 0.0
    return float(_to_numpy(val)) if hasattr(val, "detach") else float(val)
