"""Train once per source fold/window and score independently sampled targets.

JIA-144. Arrays are already aligned/cropped by the caller. Channels and label
codebooks must describe the same features/classes in every domain. A named
target is an independent recording unless explicitly declared source-heldout.
The legacy positional single-target API remains in cross_decoder.py.
"""

from dataclasses import dataclass
import hashlib
from time import perf_counter

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import get_scorer

from .decoder import sample_fold, classwise_feature_mixup
from .patterns import fit_checked


SAMPLING_VERSION = "independent-stratified-v1"
ALIGNED_SAMPLING_VERSION = "row-aligned-fallback-v1"


@dataclass
class GeneralizationTarget:
    """One target, with an explicit relationship to the source trials.

    ``source-heldout`` requires the same ordered data and labels as the source.
    ``independent`` asserts disjoint real trials, not disjoint stimulus words.
    ``row-aligned`` also asserts independent recordings, matching ``row_ids``
    to source held-out identities before same-class/random fallback. It needs
    the engine's ``source_row_ids`` and is not token-heldout generalization.
    Optional ``test_indices`` supplies one index vector per source fold for
    replay; source-heldout overrides must equal the source held-out indices.
    ``duration`` is measured from array sample zero, in seconds.
    """

    X: np.ndarray
    y: np.ndarray
    sampling: str = "independent"
    duration: float | None = None
    test_indices: object = None
    row_ids: object = None


def target_seed(random_state, source_id, target_id, fold):
    """Stable seed unaffected by Python hashing or target iteration order."""
    import json

    key = json.dumps([int(random_state), str(source_id), str(target_id), int(fold)])
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "little")


def stratified_target_indices(y, requested, seed):
    """Proportional largest-remainder allocation, without replacement.

    Cap the requested count at the population size. Fractional quota ties are
    broken by the seeded RNG; classes with quota < 1 can receive zero samples.
    No class is oversampled to force balance or to fill a small target set.
    """
    y = np.asarray(y)
    if y.ndim != 1 or not len(y) or requested < 1:
        raise ValueError("Nonempty labels and a positive requested count are required")
    requested = min(int(requested), len(y))
    rng = np.random.RandomState(seed)
    _, inverse, counts = np.unique(y, return_inverse=True, return_counts=True)
    quota = counts * (requested / len(y))
    allocated = np.floor(quota).astype(int)
    order = np.lexsort((rng.random_sample(len(counts)), -(quota - allocated)))
    allocated[order[:requested - allocated.sum()]] += 1
    selected = np.concatenate([
        rng.choice(np.flatnonzero(inverse == cls), size=n, replace=False)
        for cls, n in enumerate(allocated)
    ])
    # Keep row order stable for seeded test-NaN imputation and explicit replay.
    return np.sort(selected)


def _row_ids(values, size, name):
    ids = np.asarray(values)
    if (ids.ndim != 1 or len(ids) != size
            or not all(isinstance(v, (str, np.str_)) and v for v in ids)
            or len(set(ids)) != size):
        raise ValueError(f"{name}: row IDs must be unique nonempty strings matching rows")
    return ids


def aligned_target_indices(source_y, source_row_ids, heldout, target_y,
                           target_row_ids, seed):
    """Match all available held-out row identities before random fallback.

    Row IDs describe stimuli/occurrences in independent recordings, not shared
    real trials or unseen tokens. Reserve every exact match first. For absent
    rows, draw unused same-class target rows, then unused other-class rows only
    if necessary. Cap at target size; never replace or reject available exact
    matches to impose target-population class proportions. Output is sorted in
    target row order. The caller must preserve IDs through all earlier QC.
    """
    source_y, target_y = np.asarray(source_y), np.asarray(target_y)
    if source_y.ndim != 1 or target_y.ndim != 1 or not len(target_y):
        raise ValueError("Source/target labels must be nonempty vectors")
    source_ids = _row_ids(source_row_ids, len(source_y), "source")
    target_ids = _row_ids(target_row_ids, len(target_y), "target")
    heldout = _indices(heldout, len(source_y), "source heldout")
    lookup = {key: i for i, key in enumerate(target_ids)}
    for i, key in enumerate(source_ids):
        if key in lookup and source_y[i] != target_y[lookup[key]]:
            raise ValueError(f"Row identity has conflicting class labels: {key}")
    selected = [lookup[source_ids[i]] for i in heldout if source_ids[i] in lookup]
    matched = len(selected)
    limit = min(len(heldout), len(target_y))
    available = np.ones(len(target_y), dtype=bool)
    available[selected] = False
    rng = np.random.RandomState(seed)
    absent = [i for i in heldout if source_ids[i] not in lookup]
    # Random order avoids deterministic class preference when target size caps.
    same_class = 0
    for i in rng.permutation(absent):
        if len(selected) == limit:
            break
        pool = np.flatnonzero(available & (target_y == source_y[i]))
        if len(pool):
            chosen = int(rng.choice(pool))
            selected.append(chosen)
            available[chosen] = False
            same_class += 1
    other_class = limit - len(selected)
    if other_class:
        selected.extend(rng.choice(np.flatnonzero(available), other_class, replace=False))
    return np.sort(np.asarray(selected, dtype=np.int64)), {
        "matched_count": matched, "fallback_same_class_count": same_class,
        "fallback_other_class_count": other_class,
    }


def _indices(value, size, name):
    value = np.asarray(value)
    if (value.ndim != 1 or value.dtype.kind not in "iu" or not len(value)
            or np.any(value < 0) or np.any(value >= size)
            or len(np.unique(value)) != len(value)):
        raise ValueError(f"{name}: expected nonempty, unique, in-bounds integer indices")
    return value.astype(np.int64, copy=True)


def _domain(X, y, name):
    X, y = np.asarray(X), np.asarray(y)
    if X.ndim != 3 or min(X.shape) < 1 or X.dtype.kind not in "fiu":
        raise ValueError(f"{name}: X must be nonempty numeric (trial, channel, time)")
    if y.ndim != 1 or len(y) != len(X):
        raise ValueError(f"{name}: labels must match the trial axis")
    if np.isinf(X).any():
        raise ValueError(f"{name}: infinite features are not supported")
    if y.dtype.kind in "fc" and not np.isfinite(y).all():
        raise ValueError(f"{name}: labels must be finite")
    return X, y


def window_grid(n_samples, fs, window, step, duration=None):
    """Return exclusive end samples and end times, using the legacy grid.

    A requested grid must fit the array in full; no uninitialized or silently
    skipped cells are allowed. Arrays start at their own cropped time origin.
    """
    duration = round(n_samples / fs if duration is None else duration, 2)
    width = int(window * fs)
    n = int(np.floor((duration - window) / step)) + 1
    if n < 1 or width < 1:
        raise ValueError("Time range must contain at least one complete window")
    ends = np.array([int(round(t * fs)) for t in window + np.arange(n) * step])
    if np.any(ends - width < 0) or np.any(ends > n_samples):
        raise ValueError("Requested window grid extends outside the cropped data")
    if len(np.unique(ends)) != len(ends):
        raise ValueError("Step is smaller than the sample grid")
    return ends, ends / fs


def generalization_cluster_pvalues(obs_scores, perm_scores, cluster_forming_p=.05):
    """Legacy 2D max-cluster-mass correction within one target's time grid.

    Uses the empirical fold-mean null at each cell, not nominal 1/K. Returned
    p-values describe whole clusters and do not correct across target tasks.
    """
    from scipy.ndimage import label
    from scipy.stats import norm

    observed = obs_scores.mean(axis=-1)
    null = perm_scores.mean(axis=-1)
    valid = np.isfinite(observed) & np.isfinite(null).all(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.nanmean(null, axis=-1)
        std = np.maximum(np.nanstd(null, axis=-1, ddof=1), 1e-12)
        z_obs = (observed - mean) / std
        z_null = (null - mean[..., None]) / std[..., None]
    threshold = norm.ppf(1 - cluster_forming_p)

    def clusters(z):
        labels, count = label((z > threshold) & valid)
        masses = [float(np.nansum(z[labels == i])) for i in range(1, count + 1)]
        return labels, masses

    labels, masses = clusters(z_obs)
    n_perm = null.shape[-1]
    maxima = np.array([max(clusters(z_null[..., p])[1], default=0.)
                       for p in range(n_perm)])
    pvalues = np.ones_like(observed)
    for i, mass in enumerate(masses, 1):
        pvalues[labels == i] = (np.sum(maxima >= mass) + 1) / (n_perm + 1)
    return pvalues


def direct_cross_domain_generalized_multi_target_scores(
    X1, y1, targets, cv, cross_decoder, *, scoring="accuracy",
    n_permutations=200, n_jobs=-1, random_state=42, source_id="source",
    window=.2, step=.1, fs=128, train_duration=None,
    cluster_forming_p=.05, cluster_alpha=.05,
    evaluation="generalized", pattern_callback=None,
    source_row_ids=None,
):
    """Decode a mapping of named GeneralizationTarget objects with shared fits.

    Returns a dict with ``targets`` (per-target scores, baseline, p_values,
    time grid, sampled indices/seeds/counts/coverage), ``source_splits``, shared
    ``permutation_seeds`` and ``perm_nonconverged``, ``train_time``, fit counts
    and measured timings. Score shapes retain (train time, test time, fold)
    and (train time, test time, permutation, fold). Null fit audit shape is
    (train time, permutation, fold), counting each shared fit once.

    Seeds for fits and NaN filling retain the legacy source-fold policy.
    Only target selection uses task-specific seeds. Calls must use the same
    source_id/target keys for exact single-target versus multi-target replay.
    """
    # A callback receives only the observed fitted source model and its training
    # window. No pattern arrays or extraction are performed by default.
    if evaluation not in ("generalized", "resolved", "windowed"):
        raise ValueError("Unknown evaluation mode")
    if pattern_callback is not None and not callable(pattern_callback):
        raise ValueError("pattern_callback must be callable or None")
    start = perf_counter()
    if (not np.isfinite([fs, window, step]).all()
            or min(fs, window, step) <= 0 or n_jobs == 0):
        raise ValueError("fs/window/step must be positive and n_jobs nonzero")
    if not isinstance(n_permutations, (int, np.integer)) or n_permutations < 2:
        raise ValueError("At least two permutations are required for the empirical null")
    if not 0 < cluster_forming_p < 1 or not 0 < cluster_alpha < 1:
        raise ValueError("Cluster probabilities must lie strictly between zero and one")
    X1, y1 = _domain(X1, y1, "source")
    classes = np.unique(y1)
    if len(classes) < 2:
        raise ValueError("Source must contain at least two classes")
    raw_splits = cv.split(X1, y1) if hasattr(cv, "split") else cv
    splits = []
    for fold, (tr, te) in enumerate(raw_splits):
        tr = _indices(tr, len(y1), f"source train fold {fold}")
        te = _indices(te, len(y1), f"source test fold {fold}")
        if np.intersect1d(tr, te).size:
            raise ValueError("Source training and held-out indices overlap")
        if not np.array_equal(np.unique(y1[tr]), classes):
            raise ValueError(f"Source training fold {fold} is missing a class")
        splits.append((tr, te))
    if not splits or not targets:
        raise ValueError("At least one source fold and target are required")
    if any(not isinstance(k, str) or not k for k in targets):
        raise ValueError("Targets must have nonempty stable string names")
    if evaluation == "windowed":
        train_ends = np.array([X1.shape[-1]])
        train_time = train_ends / fs
    else:
        train_ends, train_time = window_grid(len(X1[0, 0]), fs, window, step, train_duration)
    width = X1.shape[-1] if evaluation == "windowed" else int(window * fs)
    n_folds = len(splits)
    results, domains, grids = {}, {}, {}
    for name, target in targets.items():
        if target.sampling not in ("independent", "source-heldout", "row-aligned"):
            raise ValueError(f"{name}: unsupported sampling mode {target.sampling!r}")
        X, y = _domain(target.X, target.y, name)
        if X.shape[1] != X1.shape[1] or not np.isin(y, classes).all():
            raise ValueError(f"{name}: channel count or class codebook differs from source")
        if target.sampling == "source-heldout":
            if (not np.array_equal(y, y1) or X.shape != X1.shape
                    or (X is not X1 and not np.array_equal(X, X1, equal_nan=True))):
                raise ValueError(f"{name}: source-heldout requires identical ordered source data")
        elif X is X1 or np.shares_memory(X, X1):
            raise ValueError(f"{name}: source data must use source-heldout sampling")
        if evaluation == "windowed":
            if X.shape[-1] != X1.shape[-1]:
                raise ValueError(f"{name}: whole-window sample count differs from source")
            ends, times = train_ends.copy(), train_time.copy()
        else:
            ends, times = window_grid(X.shape[-1], fs, window, step, target.duration)
        if evaluation == "resolved" and not np.array_equal(ends, train_ends):
            raise ValueError(f"{name}: resolved decoding requires identical time grids")
        n_test_windows = len(ends) if evaluation == "generalized" else 1
        grids[name], domains[name] = ends, (X, y)
        if target.test_indices is not None and len(target.test_indices) != n_folds:
            raise ValueError(f"{name}: replay indices must provide every source fold")
        indices, seeds, match_audits = [], [], []
        for fold, (_, te) in enumerate(splits):
            seed = target_seed(random_state, source_id, name, fold)
            match_audit = None
            if target.sampling == "row-aligned":
                aligned, match_audit = aligned_target_indices(
                    y1, source_row_ids, te, y, target.row_ids, seed)
            if target.test_indices is not None:
                selected = _indices(target.test_indices[fold], len(y), f"{name} fold {fold}")
                if len(selected) != min(len(te), len(y)):
                    raise ValueError("Replay size must match the capped source held-out size")
                if target.sampling == "source-heldout" and not np.array_equal(selected, te):
                    raise ValueError("Source-heldout replay must equal source held-out indices")
                if target.sampling == "row-aligned" and not np.array_equal(selected, aligned):
                    raise ValueError("Row-aligned replay differs from identity/fallback policy")
            elif target.sampling == "source-heldout":
                selected = te.copy()
            elif target.sampling == "row-aligned":
                selected = aligned
            else:
                selected = stratified_target_indices(y, len(te), seed)
            indices.append(selected)
            seeds.append(seed)
            match_audits.append(match_audit)
        actual = np.array([len(idx) for idx in indices])
        requested = np.array([len(te) for _, te in splits])
        results[name] = {
            "scores": np.full((len(train_ends), n_test_windows, n_folds), np.nan),
            "baseline": np.full((len(train_ends), n_test_windows, n_permutations, n_folds), np.nan),
            "test_time": times, "test_indices": indices,
            "test_seeds": np.array(seeds, dtype=np.uint32),
            "requested_counts": requested, "actual_counts": actual,
            "sample_size_capped": actual < requested,
            "classes": classes,
            "class_counts": np.array([[np.sum(y[idx] == cls) for cls in classes]
                                      for idx in indices]),
            "inclusion_counts": np.bincount(np.concatenate(indices), minlength=len(y)),
            "sampling": target.sampling, "n_target_trials": len(y),
        }
        if target.sampling == "row-aligned":
            for key in match_audits[0]:
                results[name][key] = np.array([a[key] for a in match_audits], dtype=np.int64)
    timings = dict(source_preparation=0., target_preparation=0., fit=0., score=0., cluster=0.)
    nonconverged = np.zeros((len(train_ends), n_permutations, n_folds), bool)
    permutation_seeds = np.empty((n_folds, n_permutations), dtype=np.int64)
    patterns = [] if pattern_callback is not None else None

    def test_windows(name, ti):
        if evaluation == "generalized":
            return enumerate(grids[name])
        return [(0, grids[name][ti])]

    scorer = get_scorer(scoring)
    for fold, (tr, te) in enumerate(splits):
        tick = perf_counter()
        # Observed training data use true-label, fold-local class donors.
        source_train, _, source_y, _ = sample_fold(X1, y1, tr, te)
        timings["source_preparation"] += perf_counter() - tick
        tick = perf_counter()
        prepared = {}
        for name, (X, y) in domains.items():
            idx = results[name]["test_indices"][fold]
            test = X[idx].copy()
            missing = np.isnan(test)
            if missing.any():
                test[missing] = np.random.RandomState(42).normal(0, 1, int(missing.sum()))
            prepared[name] = (test, y[idx])
        timings["target_preparation"] += perf_counter() - tick
        seeds = np.random.RandomState(random_state + fold).randint(0, 2**31 - 1, n_permutations)
        permutation_seeds[fold] = seeds
        estimator = clone(cross_decoder.estimator)

        fold_patterns = [] if patterns is not None else None
        # Observed fits and scores.
        for ti, end in enumerate(train_ends):
            train = source_train[..., end - width:end]
            tick = perf_counter()
            fit_checked(estimator, train, source_y)
            if patterns is not None:
                pattern = np.asarray(pattern_callback(estimator, train)).copy()
                if not pattern.size or not np.isfinite(pattern).all():
                    raise ValueError("Invalid observed source pattern")
                fold_patterns.append(pattern)
            timings["fit"] += perf_counter() - tick
            tick = perf_counter()
            for name, (test, test_y) in prepared.items():
                out = results[name]
                for tj, test_end in test_windows(name, ti):
                    x = test[..., test_end - width:test_end]
                    out["scores"][ti, tj, fold] = scorer(estimator, x, test_y)
            timings["score"] += perf_counter() - tick

        if patterns is not None:
            patterns.append(np.stack(fold_patterns))

        # Class-wise imputation depends on labels. Each null draw therefore
        # rebuilds the raw training fold using its shuffled labels, once per
        # permutation, before fitting all train windows and scoring all targets.
        def fit_permutation(seed):
            shuffled = source_y.copy()
            np.random.RandomState(seed).shuffle(shuffled)
            shuffled_train = X1[tr].copy()
            classwise_feature_mixup(shuffled_train, shuffled)
            flags = np.zeros(len(train_ends), dtype=bool)
            scores = {
                name: np.full((len(train_ends), len(grids[name]) if evaluation == "generalized" else 1), np.nan)
                for name in prepared
            }
            for ti, end in enumerate(train_ends):
                fitted = clone(cross_decoder.estimator)
                fit_checked(
                    fitted, shuffled_train[..., end - width:end], shuffled,
                    allow_nonconvergence=True,
                )
                flags[ti] = bool(
                    getattr(fitted, "lexical_pipeline_nonconverged_", False)
                )
                for name, (test, test_y) in prepared.items():
                    for tj, test_end in test_windows(name, ti):
                        x = test[..., test_end - width:test_end]
                        scores[name][ti, tj] = scorer(fitted, x, test_y)
            return scores, flags

        tick = perf_counter()
        fitted_null = Parallel(n_jobs=n_jobs, batch_size=40)(
            delayed(fit_permutation)(seed) for seed in seeds
        )
        timings["fit"] += perf_counter() - tick
        for permutation, (scores, flags) in enumerate(fitted_null):
            nonconverged[:, permutation, fold] = flags
            for name, values in scores.items():
                results[name]["baseline"][:, :, permutation, fold] = values
        del fitted_null
    tick = perf_counter()
    for out in results.values():
        if evaluation != "generalized":
            out["scores"] = out["scores"][:, 0, :]
            out["baseline"] = out["baseline"][:, 0, :, :]
        if evaluation == "windowed":
            observed = out["scores"].mean(axis=-1)
            null = out["baseline"].mean(axis=-1)
            out["p_values"] = (1 + np.sum(null >= observed[:, None], axis=-1)) / (n_permutations + 1)
        else:
            out["p_values"] = generalization_cluster_pvalues(
                out["scores"], out["baseline"], cluster_forming_p)
    timings["cluster"] = perf_counter() - tick
    timings["total"] = perf_counter() - start
    return {
        "targets": results, "source_splits": splits, "n_source_trials": len(y1),
        "train_time": train_time, "permutation_seeds": permutation_seeds,
        "perm_nonconverged": nonconverged,
        "sampling_version": (ALIGNED_SAMPLING_VERSION if any(
            t.sampling == "row-aligned" for t in targets.values()) else SAMPLING_VERSION),
        "fit_counts": {"observed": n_folds * len(train_ends),
                       "permutation": int(nonconverged.size)},
        "timings": timings, "evaluation": evaluation,
        # (window, fold, ...pattern axes); source-only, no pattern inference.
        "patterns": None if patterns is None else np.stack(patterns, axis=1),
    }


def direct_cross_domain_resolved_multi_target_scores(*args, **kwargs):
    """Same-time cross-task scores (time, fold), null (time, permutation, fold).

    Source and target origins/sampling rates must match (checked by drivers).
    Retains shared folds, imputation, fitted models and target sampling from the
    generalized engine. One-dimensional cluster correction per target curve.
    """
    return direct_cross_domain_generalized_multi_target_scores(
        *args, evaluation="resolved", **kwargs)


def direct_cross_domain_windowed_multi_target_scores(*args, **kwargs):
    """One whole pre-cropped window; preserves channel x sample features.

    No temporal averaging. Empirical one-sided p-value for this target/window;
    no correction across windows, tasks or ROIs. A caller owns named bounds.
    """
    return direct_cross_domain_generalized_multi_target_scores(
        *args, evaluation="windowed", **kwargs)
