"""Binary forward patterns and signed, family-wise permutation inference.

The estimand is Cov(X, decision_score) / SD(decision_score), in input units
per one SD of the binary score (positive towards estimator.classes_[1]).
It excludes affine inverse-transform offsets and arbitrary SVM score scale.
"""
import warnings

import numpy as np
from scipy.ndimage import label, find_objects
from scipy.stats import norm
from sklearn.exceptions import ConvergenceWarning


def fit_checked(estimator, X, y, *, allow_nonconvergence=False):
    """Fit with strict observed convergence and auditable null tolerance.

    A non-converged observed fit is invalid and raises.  A label-permutation
    fit may be retained because it is only a draw from the empirical null; in
    that case the warning is captured and exposed on the fitted estimator so
    the caller can count and save it without flooding worker logs.
    """
    with warnings.catch_warnings(record=allow_nonconvergence) as caught:
        warnings.simplefilter(
            "always" if allow_nonconvergence else "error",
            ConvergenceWarning,
        )
        estimator.fit(X, y)
    estimator.lexical_pipeline_nonconverged_ = bool(
        allow_nonconvergence
        and any(issubclass(item.category, ConvergenceWarning) for item in caught)
    )
    return estimator


def score_pattern(estimator, X):
    """Training covariance with a unit-SD score; no held-out observations."""
    scores = np.asarray(estimator.decision_function(X), dtype=float)
    if scores.ndim != 1 or len(np.unique(estimator.classes_)) != 2:
        raise ValueError("Score-normalized patterns require a binary classifier")
    scores -= scores.mean()
    sd = scores.std(ddof=1)
    if not np.isfinite(sd) or sd <= np.finfo(float).eps:
        raise ValueError("Degenerate decision score; pattern is undefined")
    flat = np.asarray(X).reshape(len(X), -1)
    centered = flat - flat.mean(axis=0)
    return ((centered.T @ (scores / sd)) / (len(X) - 1)).reshape(X.shape[1:])


def signed_clusters(z, threshold, tails=2, mass_only=False):
    """Independent last-axis runs; never connect channels/windows or signs."""
    rows = np.asarray(z).reshape(-1, z.shape[-1])
    structure = np.array([[0, 0, 0], [1, 1, 1], [0, 0, 0]])
    components = []
    for sign in ([1] if tails == 1 else [1, -1]):
        labels, count = label(sign * rows > threshold, structure=structure)
        masses = np.bincount(labels.ravel(), weights=np.abs(rows).ravel())
        if mass_only:
            components.extend(float(m) for m in masses[1:])
            continue
        for number, (row, run) in enumerate(find_objects(labels), 1):
            indices = row.start * rows.shape[1] + np.arange(run.start, run.stop)
            components.append((indices, masses[number]))
    return components


def pattern_cluster_family(observed, null, *, cluster_forming_p=.1,
                           cluster_alpha=.05, tails=2):
    """Max signed temporal-cluster mass across ALL windows and channels.

    Shapes are (windows, channels, samples) and (permutations, windows,
    channels, samples); a whole-window caller may omit the windows axis.
    Windows need not be independent. Clusters do not cross window boundaries.
    Only one window of the null is standardized at a time to bound memory.
    """
    obs = np.asarray(observed)
    null = np.asarray(null)
    if obs.ndim == 2:
        obs, null = obs[None], null[:, None]
    if obs.ndim != 3 or null.shape[1:] != obs.shape or len(null) < 2:
        raise ValueError("Expected matching window/channel/sample arrays and >=2 null draws")
    if tails not in (1, 2) or not np.isfinite(obs).all():
        raise ValueError("Invalid tails or nonfinite observed pattern")
    threshold = norm.ppf(1 - cluster_forming_p / tails)
    max_mass = np.zeros(len(null))
    observed_clusters = []
    for w in range(len(obs)):
        draw = np.array(null[:, w], dtype=float, copy=True)
        if not np.isfinite(draw).all():
            raise ValueError("Nonfinite pattern null")
        mean = draw.mean(axis=0)
        sd = np.maximum(draw.std(axis=0, ddof=1), 1e-12)
        observed_clusters.append(signed_clusters((obs[w] - mean) / sd, threshold, tails))
        draw -= mean
        draw /= sd
        for p, z in enumerate(draw):
            masses = signed_clusters(z, threshold, tails, mass_only=True)
            max_mass[p] = max(max_mass[p], max(masses, default=0.))
    pvalues = np.ones_like(obs, dtype=float)
    for w, clusters in enumerate(observed_clusters):
        for indices, mass in clusters:
            pvalues[w].ravel()[indices] = (1 + np.count_nonzero(max_mass >= mass)) / (len(null) + 1)
    pvalues = pvalues.reshape(np.shape(observed))
    return pvalues <= cluster_alpha, pvalues
